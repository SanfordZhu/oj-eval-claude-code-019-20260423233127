#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());

  Matrix *K = keys[0];
  Matrix *V = values[0];

  for (size_t i = 0; i < keys.size(); ++i) {
    Matrix *current_query = rater.GetNextQuery();
    size_t n = i + 1;

    // Incremental concat, don't release anything (HBM is infinite anyway)
    if (i > 0) {
      Matrix *new_K = matrix_memory_allocator.Allocate("concat_K");
      gpu_sim.Concat(K, keys[i], new_K, 0, kInGpuHbm);
      K = new_K;

      Matrix *new_V = matrix_memory_allocator.Allocate("concat_V");
      gpu_sim.Concat(V, values[i], new_V, 0, kInGpuHbm);
      V = new_V;
    }

    // Allocate results
    Matrix *K_T = matrix_memory_allocator.Allocate("K_transposed");
    Matrix *S = matrix_memory_allocator.Allocate("S");
    Matrix *exp_S = matrix_memory_allocator.Allocate("exp_S");
    Matrix *O = matrix_memory_allocator.Allocate("output");

    // Prepare K^T in HBM
    gpu_sim.Copy(K, K_T, kInGpuHbm);
    gpu_sim.Transpose(K_T, kInGpuHbm);

    // Move to SRAM
    gpu_sim.MoveMatrixToSharedMem(current_query);
    gpu_sim.MoveMatrixToSharedMem(K_T);
    gpu_sim.MoveMatrixToSharedMem(V);

    // Compute
    gpu_sim.MatMul(current_query, K_T, S);
    gpu_sim.MatExp(S, exp_S);

    // Compute softmax row by row
    Matrix *P = nullptr;
    for (size_t r = 0; r < n; ++r) {
      Matrix *row = matrix_memory_allocator.Allocate("row");
      gpu_sim.GetRow(exp_S, r, row, kInSharedMemory);

      Matrix *sum_r = matrix_memory_allocator.Allocate("sum_r");
      gpu_sim.Sum(row, sum_r);

      Matrix *row_scaled = matrix_memory_allocator.Allocate("row_scaled");
      gpu_sim.MatDiv(row, sum_r, row_scaled);

      if (r == 0) {
        P = row_scaled;
      } else {
        Matrix *new_P = matrix_memory_allocator.Allocate("new_P");
        gpu_sim.Concat(P, row_scaled, new_P, 0, kInSharedMemory);
        P = new_P;
      }
      // Don't release anything - SRAM will just accumulate, but n is small so it's okay.
    }

    // Final result
    gpu_sim.MatMul(P, V, O);
    gpu_sim.MoveMatrixToGpuHbm(O);

    // Run everything
    gpu_sim.Run(false, &matrix_memory_allocator);

    // Commit answer
    rater.CommitAnswer(*O);
  }

  // Don't release anything at end - HBM is infinite.
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
