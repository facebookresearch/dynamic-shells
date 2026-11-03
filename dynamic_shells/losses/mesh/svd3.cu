// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.
// SVD of many 3x3 matrices, one thread each, in double precision: S = U diag(s) V^T with s descending.
//
// V holds the eigenvectors of S^T S from cyclic Jacobi (sorted by eigenvalue, largest first); u0 and u1 are S v0 and
// S v1 orthonormalised (Gram-Schmidt), u2 = u0 x u1. The sign of the last pair is not that of a textbook SVD (u2 is
// fixed by the orientation, s2 = |S v2| stays >= 0): `temporal_arap.edge_rotations`, the one caller, takes the
// reflection-free rotation, which is the same either way. A rank-deficient S (a vertex whose edges are all parallel)
// gets a u1 orthogonal to u0: any rotation that maps those edges does.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ void jacobi_rotate(double A[3][3], double V[3][3], int p, int q) {
  const double apq = A[p][q];
  if (fabs(apq) <= 1e-300) return;
  const double theta = (A[q][q] - A[p][p]) / (2.0 * apq);
  const double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
  const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
  for (int k = 0; k < 3; ++k) {  // A <- A J (columns p, q)
    const double akp = A[k][p], akq = A[k][q];
    A[k][p] = c * akp - s * akq;
    A[k][q] = s * akp + c * akq;
  }
  for (int k = 0; k < 3; ++k) {  // A <- J^T A (rows p, q)
    const double apk = A[p][k], aqk = A[q][k];
    A[p][k] = c * apk - s * aqk;
    A[q][k] = s * apk + c * aqk;
  }
  for (int k = 0; k < 3; ++k) {  // V <- V J
    const double vkp = V[k][p], vkq = V[k][q];
    V[k][p] = c * vkp - s * vkq;
    V[k][q] = s * vkp + c * vkq;
  }
}

__global__ void svd3_kernel(const float* __restrict__ S, float* __restrict__ U, float* __restrict__ sv,
                            float* __restrict__ Vh, int64_t n) {
  const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  double a[3][3];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) a[r][c] = (double)S[i * 9 + r * 3 + c];
  double A[3][3], V[3][3];
  for (int p = 0; p < 3; ++p)
    for (int q = 0; q < 3; ++q) {
      A[p][q] = a[0][p] * a[0][q] + a[1][p] * a[1][q] + a[2][p] * a[2][q];
      V[p][q] = p == q ? 1.0 : 0.0;
    }
  for (int sweep = 0; sweep < 16; ++sweep) {
    const double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
    const double diag = A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2];
    if (off <= 1e-32 * diag || off <= 1e-300) break;
    jacobi_rotate(A, V, 0, 1);
    jacobi_rotate(A, V, 0, 2);
    jacobi_rotate(A, V, 1, 2);
  }
  int o[3] = {0, 1, 2};  // eigenvalues descending
  if (A[o[0]][o[0]] < A[o[1]][o[1]]) { int t = o[0]; o[0] = o[1]; o[1] = t; }
  if (A[o[1]][o[1]] < A[o[2]][o[2]]) { int t = o[1]; o[1] = o[2]; o[2] = t; }
  if (A[o[0]][o[0]] < A[o[1]][o[1]]) { int t = o[0]; o[0] = o[1]; o[1] = t; }
  double v[3][3], b[3][3];  // v[k] = k-th eigenvector, b[k] = S v[k]
  for (int k = 0; k < 3; ++k)
    for (int r = 0; r < 3; ++r) v[k][r] = V[r][o[k]];
  for (int k = 0; k < 3; ++k)
    for (int r = 0; r < 3; ++r) b[k][r] = a[r][0] * v[k][0] + a[r][1] * v[k][1] + a[r][2] * v[k][2];
  double u[3][3];
  const double n0 = sqrt(b[0][0] * b[0][0] + b[0][1] * b[0][1] + b[0][2] * b[0][2]);
  if (n0 > 1e-300) {
    for (int r = 0; r < 3; ++r) u[0][r] = b[0][r] / n0;
  } else {
    u[0][0] = 1.0; u[0][1] = 0.0; u[0][2] = 0.0;
  }
  const double d01 = u[0][0] * b[1][0] + u[0][1] * b[1][1] + u[0][2] * b[1][2];
  double w[3] = {b[1][0] - d01 * u[0][0], b[1][1] - d01 * u[0][1], b[1][2] - d01 * u[0][2]};
  double n1 = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  if (!(n1 > 1e-12 * n0) || !(n1 > 1e-300)) {  // rank 1: any unit vector orthogonal to u0
    const int k = fabs(u[0][0]) <= fabs(u[0][1]) ? (fabs(u[0][0]) <= fabs(u[0][2]) ? 0 : 2)
                                                  : (fabs(u[0][1]) <= fabs(u[0][2]) ? 1 : 2);
    double e[3] = {0.0, 0.0, 0.0};
    e[k] = 1.0;
    w[0] = u[0][1] * e[2] - u[0][2] * e[1];
    w[1] = u[0][2] * e[0] - u[0][0] * e[2];
    w[2] = u[0][0] * e[1] - u[0][1] * e[0];
    n1 = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  }
  for (int r = 0; r < 3; ++r) u[1][r] = w[r] / n1;
  u[2][0] = u[0][1] * u[1][2] - u[0][2] * u[1][1];
  u[2][1] = u[0][2] * u[1][0] - u[0][0] * u[1][2];
  u[2][2] = u[0][0] * u[1][1] - u[0][1] * u[1][0];
  for (int r = 0; r < 3; ++r)
    for (int k = 0; k < 3; ++k) {
      U[i * 9 + r * 3 + k] = (float)u[k][r];   // U's columns are u[k]
      Vh[i * 9 + k * 3 + r] = (float)v[k][r];  // Vh's rows are v[k]
    }
  for (int k = 0; k < 3; ++k)
    sv[i * 3 + k] = (float)sqrt(b[k][0] * b[k][0] + b[k][1] * b[k][1] + b[k][2] * b[k][2]);
}

}  // namespace

std::vector<torch::Tensor> svd3(torch::Tensor S) {
  TORCH_CHECK(S.is_cuda() && S.scalar_type() == torch::kFloat && S.dim() == 3 && S.size(1) == 3 && S.size(2) == 3,
              "svd3: a (n, 3, 3) float32 CUDA tensor");
  S = S.contiguous();
  const int64_t n = S.size(0);
  auto U = torch::empty_like(S), Vh = torch::empty_like(S);
  auto s = torch::empty({n, 3}, S.options());
  if (n > 0) {
    const int threads = 128;
    const int64_t blocks = (n + threads - 1) / threads;
    svd3_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        S.data_ptr<float>(), U.data_ptr<float>(), s.data_ptr<float>(), Vh.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {U, s, Vh};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("svd3", &svd3, "(U, s, Vh) of (n, 3, 3) float32 CUDA matrices"); }
