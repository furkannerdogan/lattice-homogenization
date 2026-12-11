// Volume and surface-area distributions of the gyroid level set g(x) on the unit cell, smooth
// in c: in each of N^3 voxels g is replaced by its first-order Taylor expansion at the voxel
// centre, and the fraction of the voxel with g <= c (and the area of the plane g = c inside it)
// is evaluated exactly for that linear function (CDF of a sum of three uniform variables).
// Error O(h^2), smooth in N -> Richardson extrapolation.
// usage: gylin N M  -> c grid c_m = -1.5 + 3 m / (M-1); writes F(M), f(M), A(M) as doubles.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static inline double p2(double x) { return x > 0 ? x * x : 0; }
static inline double p3(double x) { return x > 0 ? x * x * x : 0; }
static inline double pp(double x) { return x > 0 ? x : 0; }
// CDF and density of t for U = sum of uniform[-w/2, w/2], w sorted w1 >= w2 >= w3 >= 0
static void cdf(double t, double w1, double w2, double w3, double *F, double *f) {
  if (w3 > 1e-4 * w1) {
    double s = 0.5 * (w1 + w2 + w3), Fv = 0, fv = 0;
    for (int e = 0; e < 8; e++) {
      double a = t + s - ((e & 1) ? w1 : 0) - ((e & 2) ? w2 : 0) - ((e & 4) ? w3 : 0);
      int sg = ((e & 1) + ((e >> 1) & 1) + ((e >> 2) & 1)) & 1 ? -1 : 1;
      Fv += sg * p3(a); fv += sg * p2(a);
    }
    *F = Fv / (6 * w1 * w2 * w3); *f = fv / (2 * w1 * w2 * w3);
  } else if (w2 > 1e-4 * w1) {
    double s = 0.5 * (w1 + w2), Fv = 0, fv = 0;
    for (int e = 0; e < 4; e++) {
      double a = t + s - ((e & 1) ? w1 : 0) - ((e & 2) ? w2 : 0);
      int sg = ((e & 1) + ((e >> 1) & 1)) & 1 ? -1 : 1;
      Fv += sg * p2(a); fv += sg * pp(a);
    }
    *F = Fv / (2 * w1 * w2); *f = fv / (w1 * w2);
  } else if (w1 > 0) {
    double a = (t + 0.5 * w1) / w1;
    *F = a < 0 ? 0 : (a > 1 ? 1 : a); *f = (a > 0 && a < 1) ? 1 / w1 : 0;
  } else { *F = t >= 0 ? 1 : 0; *f = 0; }
}
int main(int argc, char **argv) {
  int N = atoi(argv[1]), M = atoi(argv[2]);
  double k = 2 * M_PI, h = 1.0 / N, dc = 3.0 / (M - 1), V = h * h * h;
  double *c = malloc(N * sizeof(double)), *s = malloc(N * sizeof(double));
  for (int i = 0; i < N; i++) { double x = (i + 0.5) * h; c[i] = cos(k * x); s[i] = sin(k * x); }
  double *F = calloc(M + 1, sizeof(double)), *step = calloc(M + 2, sizeof(double));
  double *f = calloc(M, sizeof(double)), *A = calloc(M, sizeof(double));
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
    double cx = c[i], sx = s[i], cy = c[j], sy = s[j];
    for (int l = 0; l < N; l++) {
      double cz = c[l], sz = s[l];
      double g = cx * sy + cy * sz + cz * sx;
      double ax = fabs(k * (-sx * sy + cz * cx)), ay = fabs(k * (cx * cy - sy * sz)), az = fabs(k * (cy * cz - sz * sx));
      double gn = sqrt(ax * ax + ay * ay + az * az);
      double w[3] = {ax * h, ay * h, az * h}, tmp;
      if (w[0] < w[1]) { tmp = w[0]; w[0] = w[1]; w[1] = tmp; }
      if (w[1] < w[2]) { tmp = w[1]; w[1] = w[2]; w[2] = tmp; }
      if (w[0] < w[1]) { tmp = w[0]; w[0] = w[1]; w[1] = tmp; }
      double half = 0.5 * (w[0] + w[1] + w[2]);
      int m0 = (int)ceil((g - half + 1.5) / dc), m1 = (int)floor((g + half + 1.5) / dc);
      if (m0 < 0) m0 = 0;
      if (m1 > M - 1) m1 = M - 1;
      for (int m = m0; m <= m1; m++) {
        double Fv, fv; cdf(-1.5 + m * dc - g, w[0], w[1], w[2], &Fv, &fv);
        F[m] += Fv * V; f[m] += fv * V; A[m] += fv * gn * V;
      }
      int ms = m1 + 1; if (ms < 0) ms = 0;
      if (ms <= M - 1) step[ms] += V;          // fully below c for every grid c above the band
    }
  }
  double acc = 0;
  for (int m = 0; m < M; m++) { acc += step[m]; F[m] += acc; }
  fwrite(F, sizeof(double), M, stdout); fwrite(f, sizeof(double), M, stdout); fwrite(A, sizeof(double), M, stdout);
  return 0;
}
