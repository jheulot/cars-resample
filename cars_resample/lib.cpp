#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <iostream>
#include <vector>
#include <array>
#include <list>
#include <cmath>
#include <algorithm>
#include <limits>
#include <immintrin.h> // For AVX2 intrinsics

// -------------
// pure C++ code
// -------------

inline void nearestFiltering(const double accurateRowIn,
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

  __m128i n = _mm_setr_epi32(0,1,2,3);
  n = _mm_mullo_epi32(n, _mm_set1_epi32(sizeIn));
  long int kIn = filterCenterRow * nbColsIn + filterCenterCol;
  __m128i idx = _mm_add_epi32(_mm_set1_epi32(kIn), n);
  
  if (filterCenterRow >= 0 && filterCenterRow < nbRowsIn && filterCenterCol >= 0 && filterCenterCol < nbColsIn) {

    // for ( long int b = 0; b < nbBands ; ++b) {
    //   targetVector[kOut+b*sizeOut] = sourceVector[kIn + b*sizeIn];
    // }

    for ( long int b = 0; b < nbBands/4 ; ++b) {
      __m128d vec_d = _mm_i32gather_pd(&sourceVector[kIn + (b*8+0) * sizeIn], idx, 8);
      __m128 vec_f = _mm_cvtpd_ps(vec_d);
      _mm_storeu_ps(&targetVector[kOut + b*sizeOut], vec_f);
    }

    // do the remaining bands
    for ( long int b = nbBands - nbBands%4 ; b < nbBands ; ++b) {
      targetVector[kOut+b*sizeOut] = sourceVector[kIn + b*sizeIn];
    }
  }
}

inline double bicubicFilterWeightsCalcul1(double x)
{
  return x * x * (1.5 * x - 2.5) + 1;
}

inline double bicubicFilterWeightsCalcul2(double x)
{
  return x * (x * (-0.5 * x + 2.5) - 4) + 2;
}

inline void computeBicubicFilterWeights(std::vector<double>& weights, const double relativeCoord)
{
  // Compute bicubic filter weights
  // w[0]: -2, -1[, w[1]: [-1, 0[, w[2]: [0, 1[, w[3]: [1, 2[
  // w = (a+2)|x|**3 -(a+3)|x|**2 + 1  if |x| < 1
  //   = a|x|**3 -5a|x|**2 + 8a|x| -4a if 1 < |x| < 2
  // with a = -0.5

  double x;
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
                              const long int sizeIn);

inline void bicubicFiltering(const double accurateRowIn,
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

    static std::vector<double> weightsRow(5), weightsCol(5); 
    computeBicubicFilterWeights(weightsRow, relativeRow);
    computeBicubicFilterWeights(weightsCol, relativeCol);
    
    static std::vector<double> interpCol; // static to avoid reallocation
    // Initialize interpCol to 0
    interpCol.resize(5 * nbBands);
    std::fill(interpCol.begin(), interpCol.end(), 0.0);
    
    // interpolation along row direction : input 5x5 => output 5x1
    for (long int b = 0; b < nbBands; ++b) {
      double outputValue = 0.;
      for ( int neighRowIn = -2; neighRowIn <= 2; ++neighRowIn ) {
        rowIn = filterCenterRow + neighRowIn;

        // mirror: rowIn = -rowIn + 1;
        rowIn = (rowIn < 0) ? 0 : rowIn;
        // mirror: rowIn = nbRowsIn - 1 + (nbRowsIn - rowIn) - 1;
        rowIn = (rowIn >= nbRowsIn) ? nbRowsIn - 1 : rowIn;

        for ( int neighColIn = -2; neighColIn <= 2; ++neighColIn ) {
          colIn = filterCenterCol + neighColIn;

          // mirror: colIn = -colIn + 1;
          colIn = (colIn < 0) ? 0 : colIn;
          // mirror: colIn = nbColsIn - 1 + (nbColsIn - colIn) - 1;
          colIn = (colIn >= nbColsIn) ? nbColsIn - 1 : colIn;

          kIn = rowIn * nbColsIn + colIn;
          interpCol[(neighRowIn + 2) + b * 5] +=
              weightsCol[2 - neighColIn] * sourceVector[kIn + b * sizeIn];
        }

        // interpolation along col direction : input 5x1 => output 1x1
        outputValue += weightsRow[2 - neighRowIn] * interpCol[(neighRowIn + 2) + b * 5];
      }
      targetVector[kOut + b * sizeOut] = outputValue;
    }
  }
}


void gridResampling(const double* sourceVector,
                                  const double* gridVector,
                                  float* targetVector,
                                  const long int nbRowsIn,
                                  const long int nbColsIn,
                                  const long int nbRowsGrid,
                                  const long int nbColsGrid,
                                  const long int nbBands,
                                  const long int oversampling,
                                  const std::string& interpolator,
                                  const double nodata)
{
  const long int nbRowsOut = (nbRowsGrid-1)*oversampling+1;
  const long int nbColsOut = (nbColsGrid-1)*oversampling+1;

  const long int sizeIn = nbColsIn*nbRowsIn;
  const long int sizeGrid = nbColsGrid*nbRowsGrid;
  const long int sizeOut = nbColsOut*nbRowsOut;
  const long int gridVectorSize = nbRowsGrid*nbColsGrid*2;

  double accurateRowIn, accurateColIn;

  long int rowGrid = 0, colGrid = 0;
  long int colAlpha = 0, rowAlpha = 0;
  long int kGrid1 = 0, kGrid2 = 1, kGrid3 = nbColsGrid + 1, kGrid4 = nbColsGrid;
  long int rowOut = 0, colOut = 0;
  double osP2 = (double)(oversampling * oversampling);
  long os_colA = (oversampling - colAlpha);
  long os_rowA = (oversampling - rowAlpha);


  bool bc = (interpolator == "bicubic");

  for ( long int kOut = 0 ; kOut < sizeOut  ; ++kOut ) {

    // 1. bilinear grid interpolation with oversampling
    // get column and row in source image
    double coef1 = (double)(os_colA * os_rowA);
    double coef2 = (double)(colAlpha * os_rowA);
    double coef3 = (double)(colAlpha * rowAlpha);
    double coef4 = (double)(os_colA * rowAlpha);

    accurateColIn = gridVector[kGrid1] * coef1;
    accurateColIn += gridVector[kGrid2] * coef2;
    accurateColIn += gridVector[kGrid3] * coef3;
    accurateColIn += gridVector[kGrid4] * coef4;
    accurateColIn /= osP2;

    accurateRowIn = gridVector[sizeGrid+kGrid1] * coef1;
    if(sizeGrid+kGrid2 < gridVectorSize) {
      accurateRowIn += gridVector[sizeGrid+kGrid2] * coef2;
    }else {
      accurateRowIn += gridVector[sizeGrid+kGrid1] * coef2;
    }
    if(sizeGrid+kGrid3 < gridVectorSize) {
      accurateRowIn += gridVector[sizeGrid+kGrid3] * coef3;
    } else {
      accurateRowIn += gridVector[sizeGrid+kGrid1] * coef3; 
    }
    if(sizeGrid+kGrid4 < gridVectorSize) {
      accurateRowIn += gridVector[sizeGrid+kGrid4] * coef4;
    } else{
      accurateRowIn += gridVector[sizeGrid+kGrid1] * coef4;
    }
    accurateRowIn /= osP2;

    // filter center
    accurateRowIn -= 0.5;
    accurateColIn -= 0.5;

    // 2. filtering (nearest or bicubic)
     if (bc) {
      bicubicFiltering_avx2(accurateRowIn, accurateColIn, nbRowsIn, nbColsIn,
        nbBands, targetVector, kOut, sizeOut, sourceVector, sizeIn);
     } else{
      nearestFiltering(accurateRowIn, accurateColIn, nbRowsIn, nbColsIn,
        nbBands, targetVector, kOut, sizeOut, sourceVector, sizeIn);
     }

    // 3. Increment for next call :
    //  - grid coordinates
    //  - 4 involved pixel
    //  - alpha factor to weight pixels
    colAlpha++;
    if (colAlpha == oversampling) {
      colAlpha = 0;
      colGrid++;
      kGrid1++;
      kGrid2++;
      kGrid3++;
      kGrid4++;
    }
    colOut++;
    if (colOut == nbColsOut) {
      colOut = 0;
      rowOut++;
      colGrid = 0;
      colAlpha = 0;
      rowAlpha++;
      if (rowAlpha == oversampling) {
        rowAlpha = 0;
        rowGrid++;
      }
      kGrid1 = colGrid + rowGrid * nbColsGrid;
      kGrid2 = kGrid1 + 1;
      kGrid4 = kGrid1 + nbColsGrid;
      kGrid3 = kGrid4 + 1;
      os_rowA = (oversampling - rowAlpha);
    }
    os_colA = (oversampling - colAlpha);
  }
}

// ----------------
// Python interface
// ----------------

namespace py = pybind11;

// wrap C++ function with NumPy array IO
py::array pyGrid(py::array_t<double,
     py::array::c_style | py::array::forcecast> source,
     py::array_t<double,
     py::array::c_style | py::array::forcecast> grid,
     size_t oversampling,
     std::string interpolator,
     double nodata)
{
  // check input dimensions
  if ( source.ndim()     != 3 )
    throw std::runtime_error("source should be 3-D NumPy array");
  size_t nbBands = source.shape()[0];
  size_t nbRowsIn = source.shape()[1];
  size_t nbColsIn = source.shape()[2];

  if ( grid.ndim()     != 3 )
    throw std::runtime_error("grid should be 3-D NumPy array");

  if ( grid.shape()[0] != 2 )
    throw std::runtime_error("grid should have size [2, NROWS, NCOLS]");

  size_t nbRowsGrid = grid.shape()[1];
  size_t nbColsGrid = grid.shape()[2];
  size_t nbRowsOut = (nbRowsGrid-1)*oversampling+1;
  size_t nbColsOut = (nbColsGrid-1)*oversampling+1;

  if ((interpolator != "nearest") && (interpolator != "bicubic")) {
    throw std::runtime_error("interpolator not available");
  }

  // Allocate output NumPy array
  size_t              ndim    = 3;
  std::vector<size_t> shape   = { nbBands, nbRowsOut, nbColsOut };
  std::vector<size_t> strides = { nbRowsOut*nbColsOut*sizeof(float),
          nbColsOut*sizeof(float),
          sizeof(float)};

  py::array_t<float> tgtArray(py::buffer_info(nullptr,
           sizeof(float), 
           py::format_descriptor<float>::format(),
           ndim,
           shape,
           strides,
           false  // writeable
  ));
  std::fill(tgtArray.mutable_data(), tgtArray.mutable_data() + tgtArray.size(), nodata);

  // allocate std::vector (to pass to the C++ function)
  const double* sourceVector = source.data();
  const double* gridVector = grid.data();
  float* tgtVector = tgtArray.mutable_data();

  // call pure C++ function
  gridResampling(sourceVector,
          gridVector,
          tgtVector,
          nbRowsIn,
          nbColsIn,
          nbRowsGrid,
          nbColsGrid,
          nbBands,
          oversampling,
          interpolator,
          nodata);
  
  // return 2-D NumPy array, I think here it is ok since the expected argument is
  // a pointer so there is no copy
  return tgtArray;
}

// wrap as Python module
PYBIND11_MODULE(resample, m)
{
  m.doc() = "resample";

  m.def("grid", &pyGrid, "Resampled a source image to a target image according a resampling grid",
  py::arg("source"),
  py::arg("grid"),
  py::arg("oversampling"),
  py::arg("interpolator"),
  py::arg("nodata"));
}
