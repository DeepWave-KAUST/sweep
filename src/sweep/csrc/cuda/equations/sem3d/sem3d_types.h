// The torch-typed SPEC of these structs: utils/gen_input_core.py turns it into the
// torch-free twins the drivers take (core/sem_input_core.h), their ctypes mirror
// and the layout probe; it is not compiled into the core.  Add fields here (never
// rename or remove one) and re-run the generator.
//
// sweep.sem CUDA (impl='c') backend — 3-D acoustic SEM (Hex8, axis-aligned)
// I/O structs. All buffers are Python-allocated (hard rule). Unlike the 2-D
// structs these carry an explicit ``batch`` dim: field buffers are
// (batch, n_global) and the kernels launch grid (E, batch) — the driver runs
// batch=1 today, but every new kernel is batch-ready by design.
#pragma once
#include <torch/extension.h>

namespace sem3d {

// Forward input for the 3-D acoustic SEM without a C-PML (u_tt = c^2 Laplace u:
// a c^2-free stiffness K0, then c^2 per node). The c2_j{x,y,z} names predate
// that; the fields hold the weights w3 G_{x,y,z} (no c^2).
struct Sem3dForwardInput {
    torch::Tensor ibool;              // (E, ngll^3) int64, flattened (kz,ky,kx)
    torch::Tensor D;                  // (ngll, ngll) f32
    torch::Tensor c2_jx, c2_jy, c2_jz;  // (E, ngll^3) f32 c^2-FREE weights w3 G_axis
    torch::Tensor inv_M;              // (n_global,) f32
    torch::Tensor dirichlet_idx;      // (k,) int64 (may be empty)
    torch::Tensor src_pattern;        // (n_global,) f32
    torch::Tensor wavelet;            // (nt,) f32
    torch::Tensor rec_G;              // (n_rec, ngll^3) int64
    torch::Tensor rec_W;              // (n_rec, ngll^3) f32
    // state (batch, n_global), zeroed
    torch::Tensor u, u_prev, u_next, K;
    torch::Tensor seis;               // (n_rec, nt) f32 output
    torch::Tensor save_wavefield;     // (nt, batch, n_global) OPTIONAL
    torch::Tensor fin_u, fin_u_prev;  // (n_global,) OPTIONAL (bs=1)
    int bs = 0;
    // c2_node: the per-node c^2 (n_global,) on both meshes -- the stiffness
    // is c^2-free and c^2 multiplies K0 u per node (u_tt = c^2 Laplace u).
    // deformed=1: Hex27 topography; w_J + the full per-node 3x3 inv_J drive
    // sem3d_acoustic_stiffness_deformed and c2_j{x,y,z} are ignored. The
    // metric is empty otherwise (axis-aligned Hex8).
    int deformed = 0;
    torch::Tensor c2_node;            // (n_global,)
    torch::Tensor wJ;                 // (E, ngll^3)
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // (E, ngll^3)
    double dt = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // Per-source wavelets: sem2d's SemForwardInput src_* (sem2d/sem_types.h,
    // sem2d/src_refresh.h), on the 3-D node numbering (batch = 1): src_dst is
    // field * n_global + node, the fields the source patterns in field order.
    // EMPTY src_dst = off. Additive.
    torch::Tensor src_dst, src_ptr, src_w, src_k, src_wav, src_blk;
};

// Backward input (save-all adjoint). Returns
// (grad_c2_jx, grad_c2_jy, grad_c2_jz, grad_inv_M, grad_wavelet), where
// grad_c2_jx is dL/dc2_node (n_global,) and grad_c2_j{y,z} are unused: the
// c^2-free stiffness weights are constants.
struct Sem3dBackwardInput {
    torch::Tensor ibool, D, c2_jx, c2_jy, c2_jz, inv_M, dirichlet_idx;
    torch::Tensor src_pattern, wavelet, rec_G, rec_W;
    torch::Tensor save_wavefield;     // (nt, batch, n_global) from the forward
    torch::Tensor fin_u, fin_u_prev;  // (bs=1) final levels for the reverse march
    torch::Tensor u_hi, u_lo, u_km1;  // (bs=1) rolling reconstruction levels
    int bs = 0;
    int deformed = 0;
    torch::Tensor c2_node;            // (n_global,)
    torch::Tensor wJ;                 // (E, ngll^3)
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // (E, ngll^3)
    torch::Tensor grad_syn;           // (n_rec, nt)
    torch::Tensor a_p1, a_p2, a_m, tmp, Ktmp, Ku, adj_src;   // (batch, n_global)
    torch::Tensor grad_c2_jx;         // (n_global,) dL/dc2_node
    torch::Tensor grad_c2_jy, grad_c2_jz;  // unused (may be empty)
    torch::Tensor grad_inv_M;         // (n_global,)
    torch::Tensor grad_wavelet;       // (nt,)
    double dt = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // per-source wavelets: as in Sem3dForwardInput (EMPTY src_dst = off)
    torch::Tensor src_dst, src_ptr, src_w, src_k, src_wav, src_blk;
};

// Forward input for the 3-D acoustic SEM WITH C-PML (P6). Node coefficient
// arrays a/b/db per axis, geometric weights w_jac / w_j{x,y,z}, vp2_node the
// per-node c^2 (the ONLY material tensor). State: u 3-level + psi/zeta x 3.
struct Sem3dCpmlForwardInput {
    torch::Tensor ibool, D;
    torch::Tensor w_jac, w_jx, w_jy, w_jz;        // (E, ngll^3) geometric
    torch::Tensor vp2_node, inv_M;                // (n_global,)
    torch::Tensor a_x, b_x, dbx_dx, a_y, b_y, dby_dy, a_z, b_z, dbz_dz;
    // uint8, 1 where any of b_d or db_d above is non-zero: the node kernels'
    // interior fast-path test, one byte instead of six float loads per node
    torch::Tensor band_node;
    torch::Tensor dirichlet_idx, src_pattern, wavelet, rec_G, rec_W;
    torch::Tensor u, u_prev, u_next, w_sum;
    torch::Tensor psi_x, psi_y, psi_z, zeta_x, zeta_y, zeta_z;
    torch::Tensor psi_x_n, psi_y_n, psi_z_n, zeta_x_n, zeta_y_n, zeta_z_n;
    torch::Tensor apsi_x, apsi_y, apsi_z;
    // scratch. m_d = ga_d - k_d is what the node kernels read on the interior
    // (62% of nodes, 50% of warps, at nex=48), where they enter only as that
    // difference;
    // k_d is kept for the b_d*k_d term inside the band and lives on its slab.
    // gax/gay/gaz are RETIRED -- read by nothing, kept because a pybind field
    // is ABI and the driver hands them the empty tensor.
    torch::Tensor gx, gy, gz, kx, ky, kz, gax, gay, gaz;
    torch::Tensor mx, my, mz;
    torch::Tensor seis;
    torch::Tensor save_u;                          // (nt, n_global) OPTIONAL
    torch::Tensor save_psi_x, save_psi_y, save_psi_z;
    torch::Tensor save_zeta_x, save_zeta_y, save_zeta_z;
    // save_w_sum (nt, n_global) OPTIONAL: the step's w_sum. The backward
    // reads the forward state only to recompute w_sum^k (u^k and a*psi^k
    // through grads, zeta^k through step_T), and the 3-D material gradient
    // enters through w_sum alone, so with this tape the seven above are
    // unnecessary: the drivers leave them empty. Additive.
    torch::Tensor save_w_sum;
    // boundary saving (bs=1): the history of u on the band + the final two u
    // levels. The C-PML memories are not ringed: the backward pins w_sum to
    // the three u levels the ring holds (sem2d_acoustic_cpml_pin_wsum).
    torch::Tensor band_idx;                        // (nband,) int64
    torch::Tensor band_u, band_psi_x, band_psi_y, band_psi_z;   // (nt, nband); band_psi_* retired: must be empty
    torch::Tensor band_zeta_x, band_zeta_y, band_zeta_z;        // retired: must be empty
    // retired with the memory rings (they ringed psi_d / zeta_d on
    // band_idx_d): must be 0 / empty. Kept so the layout does not move.
    int band_split = 0;
    torch::Tensor band_idx_x, band_idx_y, band_idx_z;
    // ring storage precision: 0 fp32, 1 bf16, 2 int8. int8 also needs
    // band_scale (1, nt) fp32 -- one amax per step.
    int band_kind = 0;
    torch::Tensor band_scale;
    torch::Tensor fin_u, fin_u_prev;
    int bs = 0;
    // psi_slab=1: the C-PML memory fields psi_d / zeta_d / apsi_d are stored
    // only on the index SLAB of their axis -- the planes i_d on which some
    // node has b_d != 0 -- instead of on all n_global nodes. They are exactly
    // +0.0 everywhere else (psi_d' = b_d*q + a_d*psi_d from a zero start with
    // b_d == +0.0 there), so nothing is lost and no arithmetic changes: a
    // node off the slab reads the literal 0.0f the full array held. The node
    // numbering g = (iz*ny + iy)*nx + ix gives the slot arithmetically from
    // one table per axis (tab_d[i_d] = plane index inside the slab, or -1;
    // planes_d = its inverse), so there is no per-node map. Field lengths:
    // x: nz*ny*nsx, y: nz*nsy*nx, z: nsz*ny*nx. dir_slot_d lists the
    // Dirichlet nodes that lie on the slab; ring_slot_d is retired (it held
    // the memory rings' slots) and must be empty. Additive; unset keeps the
    // full layout.
    // Not valid together with the save-all tape (save_u), which copies the
    // full arrays. See SemSlabs in kernels.cuh.
    int psi_slab = 0;
    int nx = 0, ny = 0, nz = 0, nsx = 0, nsy = 0, nsz = 0;
    torch::Tensor tab_x, tab_y, tab_z, planes_x, planes_y, planes_z;   // int32
    torch::Tensor ring_slot_x, ring_slot_y, ring_slot_z;              // int64
    torch::Tensor dir_slot_x, dir_slot_y, dir_slot_z;                 // int64
    // elem_slab (E,) int32, bit d set where element e may carry a non-zero
    // psi_d (slab.py). psi_d grows only through b_d, so an element whose
    // nodes all have b_d == 0 contributes exactly +0.0 to the a*psi half of
    // the assembly: both grads kernels then skip that axis for it -- most of
    // the mesh at production sizes (79% of the element-axis pairs at nex=32).
    // Empty = every element flagged, i.e. the pre-flag path. Additive.
    torch::Tensor elem_slab;
    // deformed=1: Hex27 topography. The full per-node 3x3 inv_J drives the
    // deformed cpml grads/grads_T; w_jx/w_jy/w_jz are ignored (w_jac reused).
    int deformed = 0;
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // (E, ngll^3)
    // columnar=1: the topography builder maps x(xi), y(eta), z(xi,eta,gamma)
    // -- X depends on ix alone and Y on iy alone (sem/mesh/hex27.py), so J is
    // lower triangular and inv_J has FOUR identically-zero components (ixy,
    // ixz, iex, iez) and TWO mesh-wide constants (ixx -> col_ixx, iey ->
    // col_iey). The deformed kernels then read wJ + igx/igy/igz instead of ten
    // (E, ngll^3) streams: 6 of 10 removed, measured 1.25x. prop_c.metric_consts
    // derives the flag from the mesh's CONTROL NODES -- where a separable map
    // leaves x bitwise constant along eta and gamma at any mesh size, unlike
    // inv_J, whose structural zeros are fp32 round-off that grows with the
    // domain -- and never takes a caller's word for it; 0 keeps the full 3x3
    // path, which is always correct.
    int columnar = 0;
    double col_ixx = 0.0, col_iey = 0.0;
    double dt = 0.0; double ihx = 0.0, ihy = 0.0, ihz = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // The exact copy of a bf16 / int8 ring's nodes on the model -- the
    // model's edge line in rim mode, its outermost element layer in full
    // mode: band_edge (nt, n_edge) fp32, and band_edge_idx (nband,) int64,
    // the order the ring is stored in: band_idx with those n_edge nodes first
    // (sem2d SemBandEdge). Saved and loaded by the ring's own kernels,
    // so the reverse march and the w_sum pin read those nodes unrounded
    // (sweep.sem.boundary_saving.ring_exact_positions). Empty = none; refused
    // next to an fp32 ring and without bs. Additive.
    torch::Tensor band_edge_idx, band_edge;
    // per-source wavelets: as in Sem3dForwardInput (EMPTY src_dst = off)
    torch::Tensor src_dst, src_ptr, src_w, src_k, src_wav, src_blk;
};

// Backward input (P6). Returns (grad_vp2_node, grad_wavelet) — the mass and
// all CPML weights are geometric in 3-D, so vp only enters via vp2_node.
struct Sem3dCpmlBackwardInput {
    torch::Tensor ibool, D, w_jac, w_jx, w_jy, w_jz, vp2_node, inv_M;
    int deformed = 0;
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // (E, ngll^3)
    // columnar=1: the topography builder maps x(xi), y(eta), z(xi,eta,gamma)
    // -- X depends on ix alone and Y on iy alone (sem/mesh/hex27.py), so J is
    // lower triangular and inv_J has FOUR identically-zero components (ixy,
    // ixz, iex, iez) and TWO mesh-wide constants (ixx -> col_ixx, iey ->
    // col_iey). The deformed kernels then read wJ + igx/igy/igz instead of ten
    // (E, ngll^3) streams: 6 of 10 removed, measured 1.25x. prop_c.metric_consts
    // derives the flag from the mesh's CONTROL NODES -- where a separable map
    // leaves x bitwise constant along eta and gamma at any mesh size, unlike
    // inv_J, whose structural zeros are fp32 round-off that grows with the
    // domain -- and never takes a caller's word for it; 0 keeps the full 3x3
    // path, which is always correct.
    int columnar = 0;
    double col_ixx = 0.0, col_iey = 0.0;
    torch::Tensor a_x, b_x, dbx_dx, a_y, b_y, dby_dy, a_z, b_z, dbz_dz;
    // uint8, 1 where any of b_d or db_d above is non-zero: the node kernels'
    // interior fast-path test, one byte instead of six float loads per node
    torch::Tensor band_node;
    torch::Tensor dirichlet_idx, src_pattern, wavelet, rec_G, rec_W;
    torch::Tensor save_u, save_psi_x, save_psi_y, save_psi_z;
    torch::Tensor save_zeta_x, save_zeta_y, save_zeta_z;
    torch::Tensor save_w_sum;     // see the forward struct; non-empty => no recompute
    torch::Tensor band_idx;
    torch::Tensor band_u, band_psi_x, band_psi_y, band_psi_z;   // band_psi_* retired: must be empty
    torch::Tensor band_zeta_x, band_zeta_y, band_zeta_z;        // retired: must be empty
    int band_split = 0;                            // retired: see the forward struct
    torch::Tensor band_idx_x, band_idx_y, band_idx_z;
    // ring storage precision: 0 fp32, 1 bf16, 2 int8. int8 also needs
    // band_scale (1, nt) fp32 -- one amax per step.
    int band_kind = 0;
    torch::Tensor band_scale;
    torch::Tensor fin_u, fin_u_prev, u_hi, u_lo, u_km1;
    // the memory fields the reverse step reads: zero (zeroed once per call)
    torch::Tensor r_psi_x, r_psi_y, r_psi_z, r_zeta_x, r_zeta_y, r_zeta_z;
    int bs = 0;
    // psi_slab=1 (see the forward struct): r_psi_d / r_zeta_d and apx/apy/apz
    // live on their axis slab. Only meaningful with bs=1 or the w_sum tape --
    // the save-all state tapes are full-length.
    int psi_slab = 0;
    int nx = 0, ny = 0, nz = 0, nsx = 0, nsy = 0, nsz = 0;
    torch::Tensor tab_x, tab_y, tab_z, planes_x, planes_y, planes_z;   // int32
    torch::Tensor ring_slot_x, ring_slot_y, ring_slot_z;              // int64
    torch::Tensor dir_slot_x, dir_slot_y, dir_slot_z;                 // int64
    // elem_slab (E,) int32, bit d set where element e may carry a non-zero
    // psi_d (slab.py). psi_d grows only through b_d, so an element whose
    // nodes all have b_d == 0 contributes exactly +0.0 to the a*psi half of
    // the assembly: both grads kernels then skip that axis for it -- most of
    // the mesh at production sizes (79% of the element-axis pairs at nex=32).
    // Empty = every element flagged, i.e. the pre-flag path. Additive.
    torch::Tensor elem_slab;
    torch::Tensor grad_syn;
    torch::Tensor gA, gB, gu_k, gw, w_sum, lu_G;
    torch::Tensor lpsi_x, lpsi_y, lpsi_z, lzeta_x, lzeta_y, lzeta_z;
    torch::Tensor lpsi_x_n, lpsi_y_n, lpsi_z_n, lzeta_x_n, lzeta_y_n, lzeta_z_n;
    torch::Tensor apx, apy, apz;
    torch::Tensor gx, gy, gz, kx, ky, kz, gax, gay, gaz;
    torch::Tensor mx, my, mz;                   // see the forward struct
    torch::Tensor gbx, gby, gbz, gbkx, gbky, gbkz, gbax, gbay, gbaz;
    torch::Tensor lapx, lapy, lapz;
    torch::Tensor grad_vp2, grad_wavelet;
    double dt = 0.0; double ihx = 0.0, ihy = 0.0, ihz = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // Domain decomposition only (additive): ownership-masked source pattern
    // for the WAVELET gradient (a global reduction; a cut PLANE is complete
    // on both strips after the adjoint exchange). Empty = use src_pattern.
    torch::Tensor src_pattern_own;
    // The exact copy of a bf16 / int8 ring's nodes on the model: see the
    // forward struct. Additive.
    torch::Tensor band_edge_idx, band_edge;
    // per-source wavelets: as in Sem3dForwardInput (EMPTY src_dst = off)
    torch::Tensor src_dst, src_ptr, src_w, src_k, src_wav, src_blk;
};

// P7: 3-D elastic (bare, natural free surface). G* are the (2/da)(2/db)
// factors WITHOUT |J| (jac carried as an (E, ngll^3) array so deformed meshes
// stay possible); material lam/mu/lam2mu chain to vp/vs/rho via build().
struct Sem3dElasticForwardInput {
    torch::Tensor ibool, D, lam, mu, lam2mu, w3, jac, inv_M;
    torch::Tensor pat_x, pat_y, pat_z, wavelet, rec_G, rec_W;
    torch::Tensor ux, uy, uz, ux_prev, uy_prev, uz_prev;
    torch::Tensor ux_next, uy_next, uz_next, Kx, Ky, Kz;
    torch::Tensor seis_x, seis_y, seis_z;
    torch::Tensor save_ux, save_uy, save_uz;      // (nt, n_global) OPTIONAL
    // deformed=1: Hex27 topography. w_J + the full per-node 3x3 inv_J drive
    // sem3d_elastic_stiffness_deformed; w3/jac/G* are ignored.
    int deformed = 0;
    torch::Tensor wJ;                             // (E, ngll^3) = w3 |J|
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;
    // columnar=1: see the C-PML structs above. prop_c.metric_consts derives it
    // from the mesh's control nodes and _elastic3d_deformed_consts already
    // carries it; 0 keeps the full 3x3 path, which is always correct.
    int columnar = 0;
    double col_ixx = 0.0, col_iey = 0.0;
    double dt = 0.0;
    double Gxx = 0.0, Gyy = 0.0, Gzz = 0.0, Gxy = 0.0, Gxz = 0.0, Gyz = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // per-source wavelets: as in Sem3dForwardInput (EMPTY src_dst = off)
    torch::Tensor src_dst, src_ptr, src_w, src_k, src_wav, src_blk;
};

// Returns (grad_lam, grad_mu, grad_lam2mu, grad_inv_M, grad_wavelet).
struct Sem3dElasticBackwardInput {
    torch::Tensor ibool, D, lam, mu, lam2mu, w3, jac, inv_M;
    torch::Tensor pat_x, pat_y, pat_z, wavelet, rec_G, rec_W;
    torch::Tensor save_ux, save_uy, save_uz;
    torch::Tensor grad_sx, grad_sy, grad_sz;
    torch::Tensor ax1, ay1, az1, ax2, ay2, az2, axm, aym, azm;
    torch::Tensor tmp_x, tmp_y, tmp_z, Kx, Ky, Kz, adj_x, adj_y, adj_z;
    torch::Tensor yx, yy, yz;
    torch::Tensor grad_lam, grad_mu, grad_lam2mu, grad_inv_M, grad_wavelet;
    int deformed = 0;
    torch::Tensor wJ;                             // (E, ngll^3) = w3 |J|
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;
    // columnar=1: see the C-PML structs above. prop_c.metric_consts derives it
    // from the mesh's control nodes and _elastic3d_deformed_consts already
    // carries it; 0 keeps the full 3x3 path, which is always correct.
    int columnar = 0;
    double col_ixx = 0.0, col_iey = 0.0;
    double dt = 0.0;
    double Gxx = 0.0, Gyy = 0.0, Gzz = 0.0, Gxy = 0.0, Gxz = 0.0, Gyz = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // per-source wavelets: as in Sem3dForwardInput (EMPTY src_dst = off)
    torch::Tensor src_dst, src_ptr, src_w, src_k, src_wav, src_blk;
};

// P8: 3-D velocity-stress elastic WITH simple per-axis CPML (ElasticVSSEM3D).
// 27-field staggered leapfrog: v x3 (global), sigma x6 + 9 velocity-gradient
// memories (element-local) + 9 divergence memories (NODAL: the C-PML recursion
// runs on the assembled divergence split by derivative direction). Coefficients
// a/b per axis element-local, and per node (a_n). Optional save-all: v history
// (adjoint propagation) + the 9 STRETCHED velocity gradients per step (what
// the lam/mu imaging needs).
struct Sem3dVsForwardInput {
    torch::Tensor ibool, D, lam, mu, lam2mu;         // (E, ngll^3)
    torch::Tensor wHx, wHy, wHz, inv_M;              // weights + 1/mass_rho
    torch::Tensor a_x, b_x, a_y, b_y, a_z, b_z;      // (E, ngll^3); empty = bare
    torch::Tensor a_n;                               // (6, n_global) a_x b_x a_y b_y a_z b_z per node; empty = bare
    torch::Tensor pat_x, pat_y, pat_z, wavelet, rec_G, rec_W;
    torch::Tensor vx, vy, vz, Rx, Ry, Rz;            // (n_global,)
    torch::Tensor P;                                 // (9, n_global) divergence by direction (scratch); empty = bare
    torch::Tensor sig;                               // (6, E*ngll^3) stress
    torch::Tensor msig;                              // (9, n_global) divergence memories
    torch::Tensor mvel;                              // (9, E*ngll^3) velocity-gradient memories
    torch::Tensor seis_x, seis_y, seis_z;
    torch::Tensor save_vx, save_vy, save_vz;         // (nt, n_global) OPTIONAL
    torch::Tensor save_gv;                           // (nt, 9, E*ngll^3) OPTIONAL
    double dt = 0.0; double ihx = 0.0, ihy = 0.0, ihz = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // deformed=1: Hex27 (ElasticVSSEM3DDeformed). w_J + the full per-node 3x3
    // inv_J drive the deformed divergence / gradient kernels; wH* / ih* are ignored.
    int deformed = 0;
    torch::Tensor wJ;                                // (E, ngll^3) = w3 |J|
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // d(xi,eta,gamma)/d(x,y,z)
    // aniso = 9 (VTI) or 21 (TTI): the Voigt stiffnesses drive the stress update
    // and lam / mu / lam2mu are ignored. cij (aniso, E*ngll^3): c11 c12 c13 c22 c23
    // c33 c44 c55 c66 for 9, c11 c12 .. c16 c22 .. c26 c33 .. c36 c44 c45 c46 c55
    // c56 c66 for 21 (ElasticVTISEM3D / ElasticTTISEM3D's bs_model_attrs order).
    int aniso = 0;
    torch::Tensor cij;
    // nsls > 0: ViscoElasticVSSEM3D(+Deformed). The GSLS memories rmem (6 nsls,
    // E*ngll^3; mechanism-major, xx yy zz xy xz yz) ride the stress update:
    // r+ = a_l r - c_l F_l(gv) with ptau / mtau (nsls, E*ngll^3) the relaxed P /
    // shear moduli times the strengths and gsls_w (2 nsls) = (a_0.., c_0..), and
    // sig takes dt/2 sum_l (r+ + r). lam / mu / lam2mu are the unrelaxed moduli.
    int nsls = 0;
    torch::Tensor ptau, mtau, gsls_w, rmem;
    // The steps [t0, t1) this call runs (t1 = 0: all nt), for the checkpointed
    // adjoint; records and the wavelet stay indexed by the global step. The v
    // history holds t1 - t0 + 1 rows, the first the v the call starts from (the
    // driver copies it in; zero at t0 = 0); the gradient history t1 - t0.
    int t0 = 0, t1 = 0;
    // per-source wavelets: as in Sem3dForwardInput (EMPTY src_dst = off)
    torch::Tensor src_dst, src_ptr, src_w, src_k, src_wav, src_blk;
};

// Returns (grad_lam, grad_mu, grad_lam2mu, grad_inv_M, grad_wavelet).
struct Sem3dVsBackwardInput {
    torch::Tensor ibool, D, lam, mu, lam2mu, wHx, wHy, wHz, inv_M;
    torch::Tensor a_x, b_x, a_y, b_y, a_z, b_z;
    torch::Tensor a_n;                               // (6, n_global); empty = bare
    torch::Tensor pat_x, pat_y, pat_z, wavelet, rec_G, rec_W;
    torch::Tensor save_vx, save_vy, save_vz, save_gv;
    torch::Tensor grad_sx, grad_sy, grad_sz;
    // adjoint state: lv x3 (global), lsig (6, E*m), lmsig (9, n_global),
    // lmvel (9, E*m); lP the divergence-by-direction adjoint (9, n_global, scratch)
    torch::Tensor lvx, lvy, lvz, lRx, lRy, lRz, adj_x, adj_y, adj_z;
    torch::Tensor lP;
    torch::Tensor lsig, lmsig, lmvel, lgv;           // lgv scratch (9, E*m)
    torch::Tensor grad_lam, grad_mu, grad_lam2mu, grad_inv_M, grad_wavelet;
    double dt = 0.0; double ihx = 0.0, ihy = 0.0, ihz = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    // deformed=1: Hex27 (ElasticVSSEM3DDeformed). w_J + the full per-node 3x3
    // inv_J drive the deformed divergence / gradient kernels; wH* / ih* are ignored.
    int deformed = 0;
    torch::Tensor wJ;                                // (E, ngll^3) = w3 |J|
    torch::Tensor ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // d(xi,eta,gamma)/d(x,y,z)
    // aniso = 9 / 21: as on the forward input; grad_cij (aniso, E*ngll^3) takes the
    // stiffness gradients and grad_lam / grad_mu / grad_lam2mu stay zero.
    int aniso = 0;
    torch::Tensor cij, grad_cij;
    // nsls > 0: as on the forward input; lrmem (6 nsls, E*ngll^3) is the memories'
    // adjoint, carried across steps, and grad_ptau / grad_mtau take their gradients.
    int nsls = 0;
    torch::Tensor ptau, mtau, gsls_w, lrmem, grad_ptau, grad_mtau;
    // The steps [t0, t1) of the forward call whose histories this one reads
    // (t1 = 0: all nt), in reverse; the adjoint state carries across calls.
    int t0 = 0, t1 = 0;
};

} // namespace sem3d

// SEM 3D Biot poroelastic velocity-stress (BiotVSSEM3DDeformed) on Hex27, save-all or
// chunked (t0, t1): sem2d's Sem2dBiotForwardInput with y. The flux copies of a node
// are grouped by their number k (1, 2, 4, 8; the eager class's _flux_blocks): the
// per-copy arrays (wr, share, the histories) run in that order -- perm maps a copy
// to its element node -- node_order lists the groups' nodes, and E / Psi are the
// groups' (n_k, k, k) blocks flattened one after the other. Isotropic drag b
// (E, ngll^3) for the viscous memory. See sem3d/biot3d_kernels.cuh.
struct Sem3dBiotForwardInput {
    torch::Tensor ibool, D, wJ, ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // (E, ngll^3)
    torch::Tensor qmask;                             // (E,)
    torch::Tensor inv_M, inv_Mp, inv_M1, inv_Mm, pin_n;   // (n_global,)
    torch::Tensor lam_d, mu, alpha, b;               // (E, ngll^3)
    torch::Tensor perm, node_order;                  // (E ngll^3,), (n_global,) int32
    torch::Tensor wr, share;                         // (E ngll^3,) in perm order
    torch::Tensor dragE, dragP;                      // the groups' blocks, flattened
    torch::Tensor a_x, b_x, a_y, b_y, a_z, b_z, a_n; // C-PML (a_n (6, n_global)); empty = bare
    torch::Tensor dirichlet_idx;                     // (k,) int64
    torch::Tensor ifc_idx, ifc_w, ifc_nx, ifc_ny, ifc_nz;   // interface points; empty = none
    torch::Tensor pat_vx, pat_vy, pat_vz, pat_p, pat_qx, pat_qy, pat_qz, wavelet;
    torch::Tensor rec_G, rec_W, rec_Ge;              // (n_rec, ngll^3)
    torch::Tensor seis;                              // (13, n_rec, nt): v xyz, p, q xyz, sig x6
    torch::Tensor vx, vy, vz, p, q, sig, r;          // state: q (3, Em), sig (6, Em), r (3, Em)
    torch::Tensor mp, mv, msig, mq;                  // C-PML: (3, Em), (9, Em), (9, ng), (3, ng)
    torch::Tensor Rx, Ry, Rz, P, Pq, gp, f, adiv, divq, dp;   // scratch
    torch::Tensor save_f, save_qs, save_rs, save_rhs, save_gv, save_q;  // histories (OPTIONAL)
    double dt = 0.0, decay = 1.0, gain = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    int velocity_mode = 0, viscous = 0;
    // the groups, k ascending: (k, number of nodes) each, unused ones 0
    int g0_k = 0, g0_n = 0, g1_k = 0, g1_n = 0, g2_k = 0, g2_n = 0, g3_k = 0, g3_n = 0;
    int t0 = 0, t1 = 0;
};

// Backward of Sem3dBiotForwardInput. Fills the gradients of the leaves.
struct Sem3dBiotBackwardInput {
    torch::Tensor ibool, D, wJ, ixx, ixy, ixz, iex, iey, iez, igx, igy, igz, qmask;
    torch::Tensor inv_M, inv_Mp, inv_M1, inv_Mm, pin_n;
    torch::Tensor lam_d, mu, alpha, b, perm, node_order, wr, share, dragE, dragP;
    torch::Tensor a_x, b_x, a_y, b_y, a_z, b_z, a_n;
    torch::Tensor dirichlet_idx, ifc_idx, ifc_w, ifc_nx, ifc_ny, ifc_nz;
    torch::Tensor pat_vx, pat_vy, pat_vz, pat_p, pat_qx, pat_qy, pat_qz, wavelet;
    torch::Tensor rec_G, rec_W, rec_Ge;
    torch::Tensor grad_seis;                         // (13, n_rec, nt) upstream
    torch::Tensor save_f, save_qs, save_rs, save_rhs, save_gv, save_q;
    torch::Tensor lvx, lvy, lvz, lp, lq, lsig, lr, lmp, lmv, lmsig, lmq;
    torch::Tensor lRx, lRy, lRz, lP, lPq, lf, ldp, ldivq, lgp, lgv, lg;
    torch::Tensor grad_inv_M, grad_inv_Mp, grad_inv_M1, grad_inv_Mm;
    torch::Tensor grad_lam_d, grad_mu, grad_alpha, grad_b, grad_wr, grad_share;
    torch::Tensor grad_dragE, grad_dragP, grad_wavelet;
    double dt = 0.0, decay = 1.0, gain = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int ndim = 3, batch = 1;
    int velocity_mode = 0, viscous = 0;
    int g0_k = 0, g0_n = 0, g1_k = 0, g1_n = 0, g2_k = 0, g2_n = 0, g3_k = 0, g3_n = 0;
    int t0 = 0, t1 = 0;
};

// The coupled solid-fluid Earth (sweep.sem.globe.GlobeSEM3D): displacement on the
// solid sub-mesh (any ibool, full per-node inv_J), SPECFEM3D_GLOBE's non-gravitating
// outer-core potential chi on the fluid sub-mesh (u = grad chi + chi grad ln rho,
// p = -rho chi_dd, mass rho/kappa), the CMB/ICB quadrature points pairing a fluid
// node with a solid node (ifc_wn = weight * normal outward from the fluid). Leapfrog,
// fluid first. Chunked: runs steps [t0, t1) (t1 = 0: all nt); records and the
// wavelet keep the global step index. The state stays in ux.. / chi, chi_prev
// between chunks (updated in place). save_* (OPTIONAL, K rows) take u^n, chi^n at
// the start of every step n of the chunk, row n - t0. See sem3d/globe.cu.
struct Sem3dGlobeForwardInput {
    torch::Tensor ibool, D, wJ, ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;  // solid (E, ngll^3)
    torch::Tensor lam, mu, lam2mu, inv_M;            // (E, ngll^3) x3, (n_global,)
    torch::Tensor pat_x, pat_y, pat_z, wavelet, rec_G, rec_W;
    torch::Tensor f_ibool, f_wJ, fxx, fxy, fxz, fex, fey, fez, fgx, fgy, fgz;  // fluid (E_f, ngll^3)
    torch::Tensor f_inv_M, glx, gly, glz;            // (n_fluid,); gl* empty = no grad ln rho term
    torch::Tensor ifc_s, ifc_f;                      // (n_ifc,) int64 solid / fluid node
    torch::Tensor ifc_wnx, ifc_wny, ifc_wnz, ifc_rho;   // (n_ifc,)
    torch::Tensor ux, uy, uz, vx, vy, vz, Kx, Ky, Kz;   // (n_global,) v: half-step velocity
    torch::Tensor chi, chi_v, Kf, af;                // (n_fluid,)
    torch::Tensor seis_x, seis_y, seis_z;            // (n_rec, nt)
    torch::Tensor save_ux, save_uy, save_uz, save_chi;   // (K, n) OPTIONAL
    // attenuation (n_sls > 0; all empty otherwise): c_l = f_l / (1 - sum beta) mu_U
    // (n_sls, E, ngll^3), the step coefficients (n_sls,) x3; the memory variables R
    // (n_sls, 5, E, ngll^3) and the previous deviatoric strain e (5, E, ngll^3),
    // carried in and out; with the tape on also the solid force of each step (K, n_global)
    torch::Tensor att_c, att_alpha, att_beta, att_gamma, att_R, att_e;
    torch::Tensor save_Kx, save_Ky, save_Kz;
    // anisotropic elements (n_ti > 0; empty otherwise): their solid indices (n_ti,)
    // int32 and dc = c - c_iso (21, n_ti, ngll^3), c11 c12 .. c66
    torch::Tensor ti_elements, ti_dc;
    // Cowling gravity (gravity = 1; empty otherwise): rho_t (-g) r^ (3, n_global),
    // rho_t H (6, n_global; xx yy zz xy xz yz), and per CMB/ICB point the factor of u.n
    // over the weight (n_ifc,); gl* then hold -(-g/vp^2) r^ on the fluid nodes
    torch::Tensor grav_g, grav_H, grav_mgw;
    // rotation (rot_two_omega = 2 Omega != 0; empty otherwise): the fluid's memory
    // arrays A, B (E_f, ngll^3), carried in and out; with the tape on also the fluid
    // force of each step (K, n_fluid)
    torch::Tensor rot_A, rot_B, save_Kf;
    // ocean load (n_ocean > 0; empty otherwise): the surface nodes (n_ocean,) int64,
    // their unit normals and 1 / (M + water) (n_ocean,); with the tape on also the
    // normal force over the mass of each step (K, n_ocean)
    torch::Tensor ocean_nodes, ocean_nx, ocean_ny, ocean_nz, ocean_rmo, save_ocean_fnc;
    // the source illumination accumulator (sweep.sem.globe.illumination; EMPTY = off):
    // (n_global,) float64, additive; every step adds |a^n|^2 at each solid node, a^n the
    // acceleration the kick takes (Coriolis and ocean terms included), globe_illum.cu
    torch::Tensor illum;
    double dt = 0.0; double rot_two_omega = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int f_n_elements = 0, f_n_global = 0, n_ifc = 0;
    int ndim = 3, batch = 1;
    int t0 = 0, t1 = 0;
    int n_sls = 0, n_ti = 0, gravity = 0, n_ocean = 0;
    // domain decomposition (sweep.sem.globe.dd): dd_phase 1 .. 5 runs one phase of step
    // dd_step (in [t0, t1); tape rows from t0) on a part whose outer elements -- those
    // touching a node another part holds -- come first in its tables: the solid elements
    // [0, dd_e_outer), the fluid ones [0, dd_f_outer), the anisotropic list's entries
    // [0, dd_ti_outer); its inner solid elements are split at dd_e_split (the list at
    // dd_ti_split) between the two exchanges. 1 the fluid's force into Kf over the outer
    // fluid elements and the coupling (Kf complete on the shared nodes: the caller sends
    // their shares), 2 over the inner fluid elements and the solid's force into K over
    // the solid elements [0, dd_e_split), 3 (the shares of Kf summed) the fluid update
    // and the coupling into K (K complete on the shared nodes: sent), 4 the solid's force
    // over [dd_e_split, n_elements), 5 (K summed) the solid update and the record; 6 is
    // 5 and then 1 of the next step. 2 and 4 touch no shared node of what is in flight,
    // so they run while the shares travel. save_Kf takes the summed Kf with or without
    // rotation. 0: [t0, t1)
    int dd_phase = 0, dd_step = 0;
    int dd_e_outer = 0, dd_f_outer = 0, dd_ti_outer = 0, dd_e_split = 0, dd_ti_split = 0;
};

// Backward of Sem3dGlobeForwardInput over the steps [t0, t1) in reverse, from the
// chunk's tape save_*. The adjoint state carries between chunks: l*1 = adjoint of
// u^{k+1} before the record of step k is added, l*2 = dt x the adjoint of the
// half-step velocity v^{k+1/2}, p1 / p2 the same for chi (zeros before the last
// chunk). The gradients accumulate.
struct Sem3dGlobeBackwardInput {
    torch::Tensor ibool, D, wJ, ixx, ixy, ixz, iex, iey, iez, igx, igy, igz;
    torch::Tensor lam, mu, lam2mu, inv_M;
    torch::Tensor pat_x, pat_y, pat_z, wavelet, rec_G, rec_W;
    torch::Tensor f_ibool, f_wJ, fxx, fxy, fxz, fex, fey, fez, fgx, fgy, fgz;
    torch::Tensor f_inv_M, glx, gly, glz;
    torch::Tensor ifc_s, ifc_f, ifc_wnx, ifc_wny, ifc_wnz, ifc_rho;
    torch::Tensor grad_sx, grad_sy, grad_sz;         // (n_rec, nt) upstream
    torch::Tensor save_ux, save_uy, save_uz, save_chi;   // the chunk's tape
    torch::Tensor lx1, ly1, lz1, lx2, ly2, lz2, p1, p2;  // adjoint state (carried)
    torch::Tensor rsx, rsy, rsz, Kx, Ky, Kz, yx, yy, yz;   // solid scratch (n_global,)
    torch::Tensor Kf, af, rf, afb;                   // fluid scratch (n_fluid,)
    torch::Tensor grad_lam, grad_mu, grad_lam2mu, grad_inv_M;
    torch::Tensor grad_f_inv_M, grad_glx, grad_gly, grad_glz, grad_ifc_rho, grad_wavelet;
    // attenuation (n_sls > 0): as the forward, the chunk's force tape save_K*, the
    // adjoint of R^k (att_rho) and beta_l x the adjoint of R^{k+1} (att_B), both
    // (n_sls, 5, E, ngll^3) and carried, and grad_att_c (n_sls, E, ngll^3)
    torch::Tensor att_c, att_alpha, att_beta, att_gamma;
    torch::Tensor save_Kx, save_Ky, save_Kz;
    torch::Tensor att_rho, att_B, grad_att_c;
    torch::Tensor ti_elements, ti_dc, grad_ti_dc;    // anisotropic elements, as the forward
    torch::Tensor grav_g, grav_H, grav_mgw;          // gravity, as the forward
    // rotation: the chunk's fluid force tape and the adjoints of A, B (carried)
    torch::Tensor save_Kf, rot_bA, rot_bB;
    // ocean load: as the forward, its tape and the gradient of ocean_rmo
    torch::Tensor ocean_nodes, ocean_nx, ocean_ny, ocean_nz, ocean_rmo, save_ocean_fnc;
    torch::Tensor grad_ocean_rmo;
    // the gradient of the source patterns, (n_global,) each, or empty (not computed): the
    // load of step k is pat w^k, so grad pat += w^k rs^k with the rs grad_wavelet reads
    torch::Tensor grad_pat_x, grad_pat_y, grad_pat_z;
    double dt = 0.0; double rot_two_omega = 0.0;
    int nt = 0, ngll = 0, n_elements = 0, n_global = 0, n_rec = 0;
    int f_n_elements = 0, f_n_global = 0, n_ifc = 0;
    int ndim = 3, batch = 1;
    int t0 = 0, t1 = 0;
    int n_sls = 0, n_ti = 0, gravity = 0, n_ocean = 0;
    // domain decomposition: dd_phase 1 .. 5 runs one phase of the adjoint of step
    // dd_step, the elements ordered as in the forward -- 1 up to the solid's adjoint
    // right-hand side rs on this part's copy of a node (the caller sends the shares of
    // the shared nodes), 2 the work of the solid elements [dd_e_outer, dd_e_split),
    // 3 (rs summed) the outer ones' and the fluid's rf (sent), 4 the inner fluid elements'
    // work and the solid elements' [dd_e_split, n_elements), 5 (rf summed) the outer
    // fluid elements' and the adjoint drift -- the forward's tape holding the summed
    // forces (save_K*, save_Kf); 6 is 5 and then 1 of the step before. 0: [t0, t1) in
    // reverse
    int dd_phase = 0, dd_step = 0;
    int dd_e_outer = 0, dd_f_outer = 0, dd_ti_outer = 0, dd_e_split = 0, dd_ti_split = 0;
    // the gradients' time integrals (every leaf's but the wavelet's) sampled every
    // grad_every steps: their kernels run on the steps k % grad_every == 0 (k the step
    // of the whole run) with the weight grad_every, SPECFEM3D_GLOBE's
    // NTSTEP_BETWEEN_COMPUTE_KERNELS; the adjoint fields and grad_wavelet (a value per
    // step) step every step. 1: every step
    int grad_every = 1;
};
