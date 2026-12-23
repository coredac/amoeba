// Reference C kernels corresponding to test/neura/kernel_fusion/test.mlir
//
// Pre-bufferize tensor workflow:
//   1. Frontend (TOSA / Torch / Linalg-on-tensors)     -> Tensor Linalg ops
//   2. mlir-amoeba-opt --convert-linalg-to-taskflow    -> Tensor taskflow.task
//   3. mlir-amoeba-opt --fuse-task                     -> Neura MII-guided fusion
//   4. mlir-amoeba-opt --taskflow-bufferization -> Memref taskflow.task

#define N 64

float A[N], B[N], C[N], D[N], E[N], F[N], G[N], H[N];
float MAT[N][N], OUT_MAT[N][N];

// 1. Producer-Consumer Fusion: C[i] = A[i] + B[i]; D[i] = C[i] * 2.0f
void test_producer_consumer(const float a[], const float b[], float d[]) {
  float mid[N];
  for (int idx = 0; idx < N; ++idx) {
    mid[idx] = a[idx] + b[idx];
  }
  for (int idx = 0; idx < N; ++idx) {
    d[idx] = mid[idx] * 2.0f;
  }
}

// 2. Multiple Consumers: two consumers merge as siblings, then absorb producer.
void test_multiple_consumers(const float a[], const float b[], float d[],
                             float e[]) {
  float mid[N];
  for (int idx = 0; idx < N; ++idx) {
    mid[idx] = a[idx] + b[idx];
  }
  for (int idx = 0; idx < N; ++idx) {
    d[idx] = mid[idx] * 2.0f;
  }
  for (int idx = 0; idx < N; ++idx) {
    e[idx] = mid[idx] + 1.0f;
  }
}

// 3. Live-Out Producer Rejected: mid escapes live-out alongside d.
void test_live_out_producer_rejected(const float a[], const float b[],
                                     float mid_out[], float d[]) {
  for (int idx = 0; idx < N; ++idx) {
    mid_out[idx] = a[idx] + b[idx];
  }
  for (int idx = 0; idx < N; ++idx) {
    d[idx] = mid_out[idx] * 2.0f;
  }
}

// 4. Shared-Input Sibling Fusion: share input a[], ResMII = 1 <= max(1, 1).
void test_sibling(const float a[], float e[], float f[]) {
  for (int idx = 0; idx < N; ++idx) {
    e[idx] = a[idx] * 3.0f;
  }
  for (int idx = 0; idx < N; ++idx) {
    f[idx] = a[idx] + 1.0f;
  }
}

// 5. No Shared Input: unfused by default, fused under enable-utilization-fusion.
void test_no_shared_input(const float a[], const float b[], float g[],
                          float h[]) {
  for (int idx = 0; idx < N; ++idx) {
    g[idx] = a[idx] * 2.0f;
  }
  for (int idx = 0; idx < N; ++idx) {
    h[idx] = b[idx] + 3.0f;
  }
}

// 6. 3-Stage Producer-Consumer Chain Fusion.
void test_chain(const float a[], const float b[], float e[]) {
  float mid0[N], mid1[N];
  for (int idx = 0; idx < N; ++idx) {
    mid0[idx] = a[idx] + b[idx];
  }
  for (int idx = 0; idx < N; ++idx) {
    mid1[idx] = mid0[idx] * 2.0f;
  }
  for (int idx = 0; idx < N; ++idx) {
    e[idx] = mid1[idx] + 1.0f;
  }
}

// 7. Elementwise Producer into Loop-Carried Reduction Consumer (RecMII).
float test_elementwise_into_reduction_recmii(const float a[], const float b[],
                                             float init_acc) {
  float mid[N];
  for (int idx = 0; idx < N; ++idx) {
    mid[idx] = a[idx] * b[idx];
  }
  float acc = init_acc;
  for (int idx = 0; idx < N; ++idx) {
    acc = (acc + mid[idx]) * 0.5f;
  }
  return acc;
}

// 8. Producer-Consumer Rejected due to 2D Broadcast MII Inflation (3 > 1 + 1).
void test_pc_rejected_mii(const float a[], const float mat[N][N],
                          float out_mat[N][N]) {
  float mid[N];
  for (int idx = 0; idx < N; ++idx) {
    float val = a[idx];
    for (int step = 0; step < 6; ++step) {
      val = (val * 1.5f) + 2.5f;
    }
    mid[idx] = val * 1.5f;
  }
  for (int row = 0; row < N; ++row) {
    for (int col = 0; col < N; ++col) {
      out_mat[row][col] =
          ((mat[row][col] + mid[row]) * mid[col]) + mat[row][col];
    }
  }
}

// 9. Sibling Rejected due to Compute Tile Pressure (ResMII = 2 > max(1, 1)).
void test_sibling_rejected_compute(const float a[], float e[], float f[]) {
  for (int idx = 0; idx < N; ++idx) {
    float val = a[idx];
    e[idx] = ((((((val * 1.5f) * 2.5f) * 1.5f) * 2.5f) * 1.5f) * 2.5f) + val;
  }
  for (int idx = 0; idx < N; ++idx) {
    float val = a[idx];
    f[idx] = ((((((val * 2.5f) * 1.5f) * 2.5f) * 1.5f) * 2.5f) * 1.5f) + val;
  }
}

// 10. Sibling Rejected due to Memory Tile Pressure (7 mem ops > 4 mem tiles).
void test_sibling_rejected_memory(const float a[], const float b[],
                                  const float c[], const float d[],
                                  const float e[], float out0[], float out1[]) {
  for (int idx = 0; idx < N; ++idx) {
    float sum = a[idx] + b[idx];
    out0[idx] = ((((sum * c[idx]) * a[idx]) + b[idx]) * c[idx]) + a[idx];
  }
  for (int idx = 0; idx < N; ++idx) {
    float sum = a[idx] + d[idx];
    out1[idx] = ((((sum * e[idx]) * a[idx]) + d[idx]) * e[idx]) + a[idx];
  }
}
