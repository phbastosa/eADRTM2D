# ifndef MODELING_CUH
# define MODELING_CUH

# include <cuda_runtime.h>

# include "../geometry/geometry.hpp"

# define DGS 8

# define NSWEEPS 4
# define MESHDIM 2

# define NTHREADS 256

class Modeling
{
private:

    bool snapshot;
    int snapCount;
    
    std::vector<int> snapId;
    
    float * snapshot_in = nullptr;
    float * snapshot_out = nullptr;

    float * h_seism_Ps = nullptr;
    float * d_seism_Ps = nullptr;

    float * h_seism_Vx = nullptr;
    float * d_seism_Vx = nullptr;

    float * h_seism_Vz = nullptr;
    float * d_seism_Vz = nullptr;

    void set_models();
    void set_wavelet();
    void set_dampers();
    void set_eikonal();

    void set_geometry();
    void set_snapshots();
    void set_seismogram();
    void set_wavefields();

    void source_injection();
    void time_propagation();
    void wavefield_refresh();
    void get_shot_position();
    
    void compute_eikonal();
    void compute_snapshots();
    void compute_seismogram();
    void export_seismograms();

    void show_information();
    void show_time_progress();

    void expand_boundary(float * input, float * output);
    void reduce_boundary(float * input, float * output);
    
protected:

    float dx, dz, dt;
    int nxx, nzz, matsize;
    int nt, nx, nz, nb, nPoints;
    int srcId, sIdx, sIdz; 
    int recId, rIdx, rIdz;
    int tlag, nsnap, isnap, fsnap;
    int timeId, nBlocks, sBlocks;

    float bd, fmax; 

    float sx, sz;
    float rx, rz;
    float dx2i, dz2i;
    int total_levels;    

    int * d_sgnv = nullptr;
    int * d_sgnt = nullptr;

    float * h_skw = nullptr;
    float * h_rkwPs = nullptr;
    float * h_rkwVx = nullptr;
    float * h_rkwVz = nullptr;

    float * d_skw = nullptr;
    float * d_rkwPs = nullptr;
    float * d_rkwVx = nullptr;
    float * d_rkwVz = nullptr;

    float * d_wavelet = nullptr;

    int * d_rIdx = nullptr;
    int * d_rIdz = nullptr;

    Geometry * geometry;

    std::string snapshot_folder;
    std::string seismogram_folder;

    float * d1D = nullptr;
    float * d2D = nullptr;

    float * h_S = nullptr;
    float * d_S = nullptr; 
    
    float * h_T = nullptr;
    float * d_T = nullptr;

    float * d_Ps = nullptr;
    float * d_Vx = nullptr;
    float * d_Vz = nullptr;

    float * d_Txx = nullptr;
    float * d_Tzz = nullptr;
    float * d_Txz = nullptr;

    float * h_B = nullptr;
    float * d_B = nullptr;     
    
    float * h_L = nullptr;
    float * d_L = nullptr; 

    float * h_M = nullptr;
    float * d_M = nullptr; 

    void set_src_weights();
    void set_rec_weights();

    void compute_velocity();
    void compute_pressure();

public:

    std::string parameters;

    void set_parameters();
    void run_wave_propagation();
};

__global__ void time_set(float * T, int matsize);

__global__ void time_init(float * T, float * S, float sx, float sz, float dx, 
                          float dz, int sIdx, int sIdz, int nzz, int nb);

__global__ void inner_sweep(float * T, float * S, int * sgnv, int * sgnt, int sgni, int sgnj, 
                            int x_offset, int z_offset, int xd, int zd, int nxx, int nzz, 
                            float dx, float dz, float dx2i, float dz2i);

__global__ void apply_source(float * Txx, float * Tzz, float * skw, float * wavelet, int sIdx, 
                             int sIdz, int tId, int nzz, float dx, float dz);

__global__ void solve_8E2T_velocity(float * Vx, float * Vz, float * Txx, float * Tzz, float * Txz, float * T, 
                                    float * B, float * damp1D, float * damp2D, float dx, float dz, float dt, 
                                    int tId, int tlag, int nxx, int nzz, int nb);

__global__ void solve_8E2T_pressure(float * Vx, float * Vz, float * Txx, float * Tzz, float * Txz, float * Ps, 
                                    float * T, float * L, float * M, int tId, int tlag, float dx, float dz, 
                                    float dt, int nxx, int nzz);

__global__ void get_seismogram_GPU(float * Ps, float * Vx, float * Vz, int * rIdx, int * rIdz, float * rkw, 
                                   float * seism_Ps, float * seism_Vx, float * seism_Vz, int nrec, int tId, 
                                   int tlag, int nt, int nzz);

__device__ float get_boundary_damper(float * damp1D, float * damp2D, int i, int j, int nxx, int nzz, int nabc);

# endif
