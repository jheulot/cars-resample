#include <immintrin.h>
#include <vector>
#include <cmath>

// Horizontal sum of a __m256d (4 doubles) -> double
static inline double sum_m256d(__m256d v) {
    // add the two 128-bit lanes
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi); // [a+c, b+d]
    s = _mm_hadd_pd(s, s);          // [a+c+b+d, a+c+b+d]
    return _mm_cvtsd_f64(s);
}

static inline double bicubicFilterWeightsCalcul1(double x)
{
  return x * x * (1.5 * x - 2.5) + 1;
}

static inline double bicubicFilterWeightsCalcul2(double x)
{
  return x * (x * (-0.5 * x + 2.5) - 4) + 2;
}

static inline std::vector<double> computeBicubicFilterWeights(const double relativeCoord)
{
  // Compute bicubic filter weights
  // w[0]: -2, -1[, w[1]: [-1, 0[, w[2]: [0, 1[, w[3]: [1, 2[
  // w = (a+2)|x|**3 -(a+3)|x|**2 + 1  if |x| < 1
  //   = a|x|**3 -5a|x|**2 + 8a|x| -4a if 1 < |x| < 2
  // with a = -0.5

  double x;
  std::vector<double> weights(5);
  // WDL unrool for loop : Normaly values are only between -0.5 & +0.5
  // Specific case are coded separately to avoid useless function calls
  if (relativeCoord < 0 && relativeCoord > -1) {
    weights[0] = 0;
    // - instead of abs because we know relativeCoord is negative
    weights[1] = bicubicFilterWeightsCalcul2(-relativeCoord + 1);
    weights[2] = bicubicFilterWeightsCalcul1(-relativeCoord);
    weights[3] = bicubicFilterWeightsCalcul1(relativeCoord + 1);
    weights[4] = bicubicFilterWeightsCalcul2(relativeCoord + 2);
  } else if (relativeCoord == 0) {
    // Center pixel: interpolation is identity
    weights[0] = 0;
    weights[1] = 0;
    weights[2] = 1;
    weights[3] = 0;
    weights[4] = 0;
  } else if (relativeCoord > 0 && relativeCoord < 1) {
    // - instead of abs because we know relativeCoord is negative
    weights[0] = bicubicFilterWeightsCalcul2(-relativeCoord + 2);
    weights[1] = bicubicFilterWeightsCalcul1(-relativeCoord + 1);
    weights[2] = bicubicFilterWeightsCalcul1(relativeCoord);
    weights[3] = bicubicFilterWeightsCalcul2(relativeCoord + 1);
    weights[4] = 0;
  } else { 
    // Generic case, for any relativeCoord value. This will not be called for valid values of
    // relativeCoord
    // (this is the original code of this function)
    for (int k=-2; k<=2; ++k) {
      x = abs(relativeCoord + k);
      if (x < 1) {
        weights[k+2] = bicubicFilterWeightsCalcul1(x);
      }
      else if (x < 2) {
        weights[k+2] = bicubicFilterWeightsCalcul2(x);
      }
      else {
        weights[k+2] = 0;
      }
    }
  }

  return weights;
}

void bicubicFiltering_avx2(const double accurateRowIn,
                              const double accurateColIn,
                              const long int nbRowsIn,
                              const long int nbColsIn,
                              const long int nbBands,
                              float* targetVector,
                              const long int kOut,
                              const long int sizeOut,
                              const double* sourceVector,
                              const long int sizeIn)
{

  long int filterCenterRow = static_cast<long int>(std::floor(accurateRowIn + 0.5));
  long int filterCenterCol = static_cast<long int>(std::floor(accurateColIn + 0.5));
  long int rowIn, colIn;

  if (filterCenterRow >= 0 && filterCenterRow < nbRowsIn && filterCenterCol >= 0 && filterCenterCol < nbColsIn) {
    long int kIn;
    double relativeRow, relativeCol;

    // relative greater or equal to 0 and lesser than 1
    relativeRow = accurateRowIn - filterCenterRow;
    relativeCol = accurateColIn - filterCenterCol;

    auto weightsRow = computeBicubicFilterWeights(relativeRow);
    auto weightsCol = computeBicubicFilterWeights(relativeCol);

    __m128i zero_vec = _mm_set1_epi32(0);
    __m128i nbColsIn_vec = _mm_set1_epi32(nbColsIn - 1);    
    __m256d weightsCol_vec = _mm256_set_pd(weightsCol[4], weightsCol[3], weightsCol[1], weightsCol[0]);
    __m128i neighColIn_vec = _mm_set_epi32(-2, -1, 1, 2); // e3=-2 ... e0=+2
        
    // interpolation along row direction : input 5x5 => output 5x1
    for (long int b = 0; b < nbBands; ++b) {
      // double outputValue = 0.;
      double interpCol[5];
      #pragma GCC unroll 5
      for ( int neighRowIn = -2; neighRowIn <= 2; ++neighRowIn ) {
        rowIn = filterCenterRow + neighRowIn;

        // mirror: rowIn = -rowIn + 1;
        rowIn = (rowIn < 0) ? 0 : rowIn;
        // mirror: rowIn = nbRowsIn - 1 + (nbRowsIn - rowIn) - 1;
        rowIn = (rowIn >= nbRowsIn) ? nbRowsIn - 1 : rowIn;

        // neighColIn values: -2, -1, +1, +2 (we pack these 4 into lanes)
        // _mm_set_epi32(e3,e2,e1,e0) -> lane0 == e0, lane3 == e3
        __m128i filterCenterCol_vec = _mm_set1_epi32(filterCenterCol);
        __m128i colIn_vec = _mm_add_epi32(filterCenterCol_vec, neighColIn_vec);

        // clamp 0..nbColsIn-1
        colIn_vec = _mm_max_epi32(colIn_vec, zero_vec);
        colIn_vec = _mm_min_epi32(colIn_vec, nbColsIn_vec);

        // kIn_vec lanes: base-2, base-1, base, base+1 (in lanes 3..0)
        __m128i base_vec = _mm_set1_epi32(rowIn * nbColsIn);
        __m128i kIn_vec = _mm_add_epi32(base_vec, colIn_vec);

        // build source_vec so its lanes correspond to neighbors -2,-1,0,1
        // src base for band b
        const double *src_ptr = sourceVector + b * sizeIn;
        // kIn_vec is the __m128i of 4 int indices you already computed
        __m256d source_vec = _mm256_i32gather_pd(src_ptr, kIn_vec, 8); // scale = sizeof(double)

        // weights mapping for packed neighbors [-2, -1, +1, +2]:
        // neigh -2 -> weightsCol[4], -1 -> weightsCol[3], +1 -> weightsCol[1], +2 -> weightsCol[0]
        
        __m256d mul_vec = _mm256_mul_pd(source_vec, weightsCol_vec);

        // reduce the 4 packed products and add the +2 neighbor that we handle separately
        double sum4 = sum_m256d(mul_vec);

        // neigh 0 (clamped) handled separately now
        int col_zero = filterCenterCol;
        col_zero = (col_zero < 0) ? 0 : col_zero;
        col_zero = (col_zero >= nbColsIn) ? nbColsIn - 1 : col_zero;
        double lastVal = weightsCol[2] * sourceVector[rowIn * nbColsIn + col_zero + b * sizeIn];
        double sum = sum4 + lastVal;

        interpCol[neighRowIn + 2] = sum;
      }

      // verctorized version of the weighted sum of interpCol[5]
      __m256d interpCol_vec = _mm256_loadu_pd(interpCol);
      __m256d weightsRow_vec = _mm256_set_pd(weightsRow[1], weightsRow[2], weightsRow[3], weightsRow[4]);
      __m256d mul_vec = _mm256_mul_pd(interpCol_vec, weightsRow_vec);
      double outputValue = sum_m256d(mul_vec) + weightsRow[0] * interpCol[4];

      targetVector[kOut + b * sizeOut] = outputValue;
    }
  }
}
