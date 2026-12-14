# include "modeling.cuh"

void Modeling::set_parameters()
{
    nx = std::stoi(catch_parameter("x_samples", parameters));
    nz = std::stoi(catch_parameter("z_samples", parameters));

    dx = std::stof(catch_parameter("x_spacing", parameters));
    dz = std::stof(catch_parameter("z_spacing", parameters));

    nt = std::stoi(catch_parameter("time_samples", parameters));
    dt = std::stof(catch_parameter("time_spacing", parameters));
    
    fmax = std::stof(catch_parameter("max_frequency", parameters));

    nb = std::stoi(catch_parameter("boundary_samples", parameters));
    bd = std::stof(catch_parameter("boundary_damping", parameters));
    
    isnap = std::stoi(catch_parameter("beg_snap", parameters));
    fsnap = std::stoi(catch_parameter("end_snap", parameters));
    nsnap = std::stoi(catch_parameter("num_snap", parameters));

    snapshot = str2bool(catch_parameter("snapshot", parameters));

    snapshot_folder = catch_parameter("snapshot_folder", parameters);
    seismogram_folder = catch_parameter("seismogram_folder", parameters);

    nPoints = nx*nz;

    nxx = nx + 2*nb;
    nzz = nz + 2*nb;

    matsize = nxx*nzz;

    set_models();
    set_wavelet();
    set_dampers();
    set_eikonal();
    set_geometry();
    set_snapshots();
    set_seismogram();
    set_wavefields();
}

void Modeling::set_models()
{
    std::string vp_file = catch_parameter("vp_file", parameters);
    std::string vs_file = catch_parameter("vs_file", parameters);
    std::string ro_file = catch_parameter("ro_file", parameters);

    auto * vp = new float[nPoints]();
    auto * vs = new float[nPoints]();
    auto * ro = new float[nPoints]();

    auto * Vp = new float[matsize]();
    auto * Vs = new float[matsize]();
    auto * Ro = new float[matsize]();
    
    import_binary_float(vp_file, vp, nPoints);
    import_binary_float(vs_file, vs, nPoints);
    import_binary_float(ro_file, ro, nPoints);
    
    expand_boundary(vp, Vp);
    expand_boundary(vs, Vs);
    expand_boundary(ro, Ro);

    h_S = new float[matsize]();
    h_B = new float[matsize]();
    h_L = new float[matsize]();
    h_M = new float[matsize]();

    for (int index = 0; index < matsize; index++)
    {
        h_S[index] = 1.0f / Vp[index];
        h_B[index] = 1.0f / Ro[index];

        h_M[index] = Ro[index]*Vs[index]*Vs[index];
        h_L[index] = Ro[index]*Vp[index]*Vp[index] - 2.0f*h_M[index];
    }

    cudaMalloc((void**)&(d_S), matsize*sizeof(float));
    cudaMalloc((void**)&(d_B), matsize*sizeof(float));
    cudaMalloc((void**)&(d_L), matsize*sizeof(float));
    cudaMalloc((void**)&(d_M), matsize*sizeof(float));
    
    cudaMemcpy(d_S, h_S, matsize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, matsize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_L, h_L, matsize*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_M, h_M, matsize*sizeof(float), cudaMemcpyHostToDevice);

    delete[] vp; delete[] vs; delete[] ro; 
    delete[] Vp; delete[] Vs; delete[] Ro;
}

void Modeling::expand_boundary(float * input, float * output)
{
    for (int index = 0; index < nPoints; index++)
    {
        int i = (int) (index % nz);  
        int j = (int) (index / nz);    

        output[(i + nb) + (j + nb)*nzz] = input[i + j*nz];     
    }

    for (int i = 0; i < nb; i++)
    {
        for (int j = nb; j < nxx - nb; j++)
        {
            output[i + j*nzz] = output[nb + j*nzz];
            output[(nzz - i - 1) + j*nzz] = output[(nzz - nb - 1) + j*nzz];
        }
    }

    for (int i = 0; i < nzz; i++)
    {
        for (int j = 0; j < nb; j++)
        {
            output[i + j*nzz] = output[i + nb*nzz];
            output[i + (nxx - j - 1)*nzz] = output[i + (nxx - nb - 1)*nzz];
        }
    }
}

void Modeling::reduce_boundary(float * input, float * output)
{
    for (int index = 0; index < nPoints; index++)
    {
        int i = (int) (index % nz);  
        int j = (int) (index / nz);    

        output[i + j*nz] = input[(i + nb) + (j + nb)*nzz];
    }
}

void Modeling::set_wavelet()
{
    float * signal_aux1 = new float[nt]();
    float * signal_aux2 = new float[nt]();

    float t0 = 2.0f*sqrtf(M_PI) / fmax;
    float fc = fmax / (3.0f * sqrtf(M_PI));

    tlag = (int)((t0 - 0.5f*dt) / dt) - 1;

    for (int n = 0; n < nt; n++)
    {
        float td = n*dt - t0;

        float arg = M_PI*M_PI*M_PI*fc*fc*td*td;

        signal_aux1[n] = 1e5f*(1.0f - 2.0f*arg)*expf(-arg);
    }

    for (int n = 0; n < nt; n++)
    {
        float summation = 0;
        for (int i = 0; i < n; i++)
            summation += signal_aux1[i];    
        
        signal_aux2[n] = summation;
    }

    double * time_domain = (double *) fftw_malloc(nt*sizeof(double));

    fftw_complex * freq_domain = (fftw_complex *) fftw_malloc(nt*sizeof(fftw_complex));

    fftw_plan forward_plan = fftw_plan_dft_r2c_1d(nt, time_domain, freq_domain, FFTW_ESTIMATE);
    fftw_plan inverse_plan = fftw_plan_dft_c2r_1d(nt, freq_domain, time_domain, FFTW_ESTIMATE);

    double df = 1.0 / (nt * dt);  
    
    std::complex<double> j(0.0, 1.0);  

    for (int k = 0; k < nt; k++) time_domain[k] = (double) signal_aux2[k];

    fftw_execute(forward_plan);

    for (int k = 0; k < nt; ++k) 
    {
        double f = (k <= nt / 2) ? k * df : (k - nt) * df;
        
        std::complex<double> half_derivative_filter = std::pow(2.0 * M_PI * f * j, 0.5);  

        std::complex<double> complex_freq(freq_domain[k][0], freq_domain[k][1]);
        std::complex<double> filtered_freq = complex_freq * half_derivative_filter;

        freq_domain[k][0] = filtered_freq.real();
        freq_domain[k][1] = filtered_freq.imag();
    }

    fftw_execute(inverse_plan);    

    for (int k = 0; k < nt; k++) signal_aux1[k] = (float) time_domain[k] / nt;

    cudaMalloc((void**)&(d_wavelet), nt*sizeof(float));

    cudaMemcpy(d_wavelet, signal_aux1, nt*sizeof(float), cudaMemcpyHostToDevice);

    delete[] signal_aux1;
    delete[] signal_aux2;
}

void Modeling::set_dampers()
{
    float * damp1D = new float[nb]();
    float * damp2D = new float[nb*nb]();

    for (int i = 0; i < nb; i++) 
    {
        damp1D[i] = expf(-powf(bd * (nb - i), 2.0f));
    }

    for(int i = 0; i < nb; i++) 
    {
        for (int j = 0; j < nb; j++)
        {   
            damp2D[j + i*nb] += damp1D[i];
            damp2D[i + j*nb] += damp1D[i];
        }
    }

    for (int index = 0; index < nb*nb; index++)
        damp2D[index] -= 1.0f;

	cudaMalloc((void**)&(d1D), nb*sizeof(float));
	cudaMalloc((void**)&(d2D), nb*nb*sizeof(float));

	cudaMemcpy(d1D, damp1D, nb*sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d2D, damp2D, nb*nb*sizeof(float), cudaMemcpyHostToDevice);

    delete[] damp1D;
    delete[] damp2D;
}

void Modeling::set_eikonal()
{
    dz2i = 1.0f / (dz * dz);
    dx2i = 1.0f / (dx * dx);

    total_levels = (nxx - 1) + (nzz - 1);

    std::vector<std::vector<int>> sgnv = {{1, 1}, {0, 1},  {1, 0}, {0, 0}};
    std::vector<std::vector<int>> sgnt = {{1, 1}, {-1, 1}, {1, -1}, {-1, -1}};

    int * h_sgnv = new int [NSWEEPS*MESHDIM]();
    int * h_sgnt = new int [NSWEEPS*MESHDIM](); 

    for (int index = 0; index < NSWEEPS*MESHDIM; index++)
    {
        int j = index / NSWEEPS;
    	int i = index % NSWEEPS;				

	    h_sgnv[i + j*NSWEEPS] = sgnv[i][j];
	    h_sgnt[i + j*NSWEEPS] = sgnt[i][j];    
    }

    cudaMalloc((void**)&(d_T), matsize*sizeof(float));

    cudaMalloc((void**)&(d_sgnv), NSWEEPS*MESHDIM*sizeof(int));
    cudaMalloc((void**)&(d_sgnt), NSWEEPS*MESHDIM*sizeof(int));
    
    cudaMemcpy(d_sgnv, h_sgnv, NSWEEPS*MESHDIM*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sgnt, h_sgnt, NSWEEPS*MESHDIM*sizeof(int), cudaMemcpyHostToDevice);

    std::vector<std::vector<int>>().swap(sgnv);
    std::vector<std::vector<int>>().swap(sgnt);

    delete[] h_sgnt;
    delete[] h_sgnv;
}

void Modeling::set_geometry()
{
    geometry = new Geometry();
    geometry->parameters = parameters;
    geometry->set_parameters();

    cudaMalloc((void**)&(d_skw), DGS*DGS*sizeof(float));

    cudaMalloc((void**)&(d_rIdx), geometry->nrec*sizeof(int));
    cudaMalloc((void**)&(d_rIdz), geometry->nrec*sizeof(int));
    
    cudaMalloc((void**)&(d_rkwPs), DGS*DGS*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_rkwVx), DGS*DGS*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_rkwVz), DGS*DGS*geometry->nrec*sizeof(float));

    set_rec_weights();
}

void Modeling::set_snapshots()
{
    if (snapshot)
    {
        if (nsnap == 1) 
            snapId.push_back(isnap);
        else 
        {
            for (int i = 0; i < nsnap; i++) 
                snapId.push_back(isnap + i * (fsnap - isnap) / (nsnap - 1));
        }
        
        snapshot_in = new float[matsize]();
        snapshot_out = new float[nPoints]();
    }
}

void Modeling::set_seismogram()
{
    h_seism_Ps  = new float[nt*geometry->nrec]();
    h_seism_Vx = new float[nt*geometry->nrec]();
    h_seism_Vz = new float[nt*geometry->nrec]();

    cudaMalloc((void**)&(d_seism_Ps), nt*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_seism_Vx), nt*geometry->nrec*sizeof(float));
    cudaMalloc((void**)&(d_seism_Vz), nt*geometry->nrec*sizeof(float));
}

void Modeling::set_wavefields()
{
    cudaMalloc((void**)&(d_T), matsize*sizeof(float));

    cudaMalloc((void**)&(d_Ps), matsize*sizeof(float));
    cudaMalloc((void**)&(d_Vx), matsize*sizeof(float));
    cudaMalloc((void**)&(d_Vz), matsize*sizeof(float));

    cudaMalloc((void**)&(d_Txx), matsize*sizeof(float));
    cudaMalloc((void**)&(d_Tzz), matsize*sizeof(float));
    cudaMalloc((void**)&(d_Txz), matsize*sizeof(float));
}

void Modeling::run_wave_propagation()
{
    for (srcId = 0; srcId < geometry->nsrc; srcId++)  
    {
        get_shot_position();                      
        time_propagation();
        show_information();
        export_seismograms();
    }
}

void Modeling::get_shot_position()
{
    sx = geometry->xsrc[srcId];
    sz = geometry->zsrc[srcId];

    sIdx = (int)(sx / dx);
    sIdz = (int)(sz / dz);

    set_src_weights();

    sIdx += nb;
    sIdz += nb;
}

void Modeling::set_src_weights()
{
    float * h_skw = new float[DGS*DGS]();

    auto skw = kaiser_weights(sx, sz, sIdx, sIdz, dx, dz);

    for (int xId = 0; xId < DGS; xId++)
        for (int zId = 0; zId < DGS; zId++)
            h_skw[zId + xId*DGS] = skw[zId][xId];

    cudaMemcpy(d_skw, h_skw, DGS*DGS*sizeof(float), cudaMemcpyHostToDevice);
    
    delete[] h_skw;
}

void Modeling::set_rec_weights()
{
    int * h_rIdx = new int[geometry->nrec]();
    int * h_rIdz = new int[geometry->nrec]();

    float * h_rkwPs = new float[DGS*DGS*geometry->nrec]();
    float * h_rkwVx = new float[DGS*DGS*geometry->nrec]();
    float * h_rkwVz = new float[DGS*DGS*geometry->nrec]();

    for (recId = 0; recId < geometry->nrec; recId++)
    {
        float rx = geometry->xrec[recId];
        float rz = geometry->zrec[recId];
        
        int rIdx = (int)(rx / dx);
        int rIdz = (int)(rz / dz);
    
        auto rkwPs = kaiser_weights(rx, rz, rIdx, rIdz, dx, dz);
        auto rkwVx = kaiser_weights(rx + 0.5f*dx, rz, rIdx, rIdz, dx, dz);
        auto rkwVz = kaiser_weights(rx, rz + 0.5f*dz, rIdx, rIdz, dx, dz);
        
        for (int zId = 0; zId < DGS; zId++)
        {
            for (int xId = 0; xId < DGS; xId++)
            {
                h_rkwPs[zId + xId*DGS + recId*DGS*DGS] = rkwPs[zId][xId];
                h_rkwVx[zId + xId*DGS + recId*DGS*DGS] = rkwVx[zId][xId];
                h_rkwVz[zId + xId*DGS + recId*DGS*DGS] = rkwVz[zId][xId];
            }
        }

        h_rIdx[recId] = rIdx + nb;
        h_rIdz[recId] = rIdz + nb;
    }

    cudaMemcpy(d_rkwPs, h_rkwPs, DGS*DGS*geometry->nrec*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rkwVz, h_rkwVz, DGS*DGS*geometry->nrec*sizeof(float), cudaMemcpyHostToDevice);

    cudaMemcpy(d_rIdx, h_rIdx, geometry->nrec*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rIdz, h_rIdz, geometry->nrec*sizeof(int), cudaMemcpyHostToDevice);

    delete[] h_rkwPs;
    delete[] h_rkwVx;
    delete[] h_rkwVz;
    delete[] h_rIdx;
    delete[] h_rIdz;
}

void Modeling::show_information()
{
    auto clear = system("clear");
    
    std::cout << "-----------------------------------------------------------\n";
    std::cout << " \033[34meFWI2D\033[0;0m -------------------------------------------\n";
    std::cout << "-----------------------------------------------------------\n\n";

    std::cout << "Model dimensions: (z = " << (nz - 1)*dz << ", x = " << (nx - 1) * dx <<") m\n\n";

    std::cout << "Running shot " << srcId + 1 << " of " << geometry->nsrc << " in total\n\n";

    std::cout << "Current shot position: (z = " << sz << ", x = " << sx << ") m\n\n";

    std::cout << "Elastic Isotropic Modeling with SSG-FD Method\n";
}

void Modeling::time_propagation()
{
    compute_eikonal();
    wavefield_refresh();

    if (snapshot)
    {
        snapCount = 0;

        cudaMemcpy(snapshot_in, d_T, matsize*sizeof(float), cudaMemcpyDeviceToHost);
        reduce_boundary(snapshot_in, snapshot_out);
        export_binary_float(snapshot_folder + "eikonal_" + std::to_string(nz) + "x" + std::to_string(nx) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    
    }

    for (timeId = 0; timeId < nt + tlag; timeId++)
    {
        source_injection();
        compute_velocity();
        compute_pressure();
        compute_snapshots();
        compute_seismogram();    
        show_time_progress();
    }
}

void Modeling::compute_eikonal()
{
    int min_level = std::min(nxx, nzz);
    int max_level = std::max(nxx, nzz);

    int z_offset, x_offset, n_elements;

    dim3 grd_set(NTHREADS);
    dim3 blk_set((matsize + grd_set.x - 1) / grd_set.x);

    time_set<<<grd_set,blk_set>>>(d_T, matsize);

    dim3 grd_init(1,1,1);
    dim3 blk_init(MESHDIM+1,MESHDIM+1,1);

    time_init<<<grd_init,blk_init>>>(d_T,d_S,sx,sz,dx,dz,sIdx,sIdz,nzz,nb);

    for (int sweep = 0; sweep < NSWEEPS; sweep++)
    { 
        int zd = (sweep == 2 || sweep == 3) ? -1 : 1; 
        int xd = (sweep == 0 || sweep == 2) ? -1 : 1;

        int sgni = sweep + 0*NSWEEPS;
        int sgnj = sweep + 1*NSWEEPS;

        for (int level = 0; level < total_levels; level++)
        {
            z_offset = (sweep == 0) ? ((level < nxx) ? 0 : level - nxx + 1) :
                       (sweep == 1) ? ((level < nzz) ? nzz - level - 1 : 0) :
                       (sweep == 2) ? ((level < nzz) ? level : nzz - 1) :
                                      ((level < nxx) ? nzz - 1 : nzz - 1 - (level - nxx + 1));

            x_offset = (sweep == 0) ? ((level < nxx) ? level : nxx - 1) :
                       (sweep == 1) ? ((level < nzz) ? 0 : level - nzz + 1) :
                       (sweep == 2) ? ((level < nzz) ? nxx - 1 : nxx - 1 - (level - nzz + 1)) :
                                      ((level < nxx) ? nxx - level - 1 : 0);

            n_elements = (level < min_level) ? level + 1 : 
                         (level >= max_level) ? total_levels - level : 
                         total_levels - min_level - max_level + level;

            int nblk = (int)((n_elements + NTHREADS - 1) / NTHREADS);

            inner_sweep<<<nblk, NTHREADS>>>(d_T, d_S, d_sgnv, d_sgnt, sgni, sgnj, 
                       x_offset, z_offset, xd, zd, nxx, nzz, dx, dz, dx2i, dz2i); 
        }
    }
}

void Modeling::wavefield_refresh()
{
    cudaMemset(d_Ps, 0.0f, matsize*sizeof(float));
    cudaMemset(d_Vx, 0.0f, matsize*sizeof(float));
    cudaMemset(d_Vz, 0.0f, matsize*sizeof(float));
    
    cudaMemset(d_Txx, 0.0f, matsize*sizeof(float));
    cudaMemset(d_Tzz, 0.0f, matsize*sizeof(float));
    cudaMemset(d_Txz, 0.0f, matsize*sizeof(float));

    cudaMemset(d_seism_Ps, 0.0f, nt*geometry->nrec*sizeof(float));
    cudaMemset(d_seism_Vx, 0.0f, nt*geometry->nrec*sizeof(float));
    cudaMemset(d_seism_Vz, 0.0f, nt*geometry->nrec*sizeof(float));
}

void Modeling::source_injection()
{
    dim3 grd(1,1,1);
    dim3 blk(DGS,DGS,1);

    if (timeId < nt) 
        apply_source<<<grd,blk>>>(d_Txx, d_Tzz, d_skw, d_wavelet, sIdx, sIdz, timeId, nzz, dx, dz);     
}

void Modeling::compute_velocity()
{
    dim3 grd(NTHREADS);
    dim3 blk((matsize + grd.x - 1) / grd.x);

    solve_8E2T_velocity<<<grd,blk>>>(d_Vx,d_Vz,d_Txx,d_Tzz,d_Txz,d_T,d_B,d1D,
                                     d2D,dx,dz,dt,timeId,tlag,nxx,nzz,nb);
}

void Modeling::compute_pressure()
{
    dim3 grd(NTHREADS);
    dim3 blk((matsize + grd.x - 1) / grd.x);

    solve_8E2T_pressure<<<grd,blk>>>(d_Vx,d_Vz,d_Txx,d_Tzz,d_Txz,d_Ps,d_T,
                                     d_L,d_M,timeId,tlag,dx,dz,dt,nxx,nzz);
}

void Modeling::compute_snapshots()
{
    if (snapshot)
    {
        if (snapCount < snapId.size())
        {
            if ((timeId-tlag) == snapId[snapCount])
            {
                cudaMemcpy(snapshot_in, d_Ps, matsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Ps_step" + std::to_string(timeId-tlag) + "_" + std::to_string(nz) + "x" + std::to_string(nx) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Vx, matsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Vx_step" + std::to_string(timeId-tlag) + "_" + std::to_string(nz) + "x" + std::to_string(nx) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    
                
                cudaMemcpy(snapshot_in, d_Vz, matsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Vz_step" + std::to_string(timeId-tlag) + "_" + std::to_string(nz) + "x" + std::to_string(nx) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Txx, matsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Txx_step" + std::to_string(timeId-tlag) + "_" + std::to_string(nz) + "x" + std::to_string(nx) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Tzz, matsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Tzz_step" + std::to_string(timeId-tlag) + "_" + std::to_string(nz) + "x" + std::to_string(nx) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    

                cudaMemcpy(snapshot_in, d_Txz, matsize*sizeof(float), cudaMemcpyDeviceToHost);
                reduce_boundary(snapshot_in, snapshot_out);
                export_binary_float(snapshot_folder + "snapshot_Txz_step" + std::to_string(timeId-tlag) + "_" + std::to_string(nz) + "x" + std::to_string(nx) + "_shot_" + std::to_string(srcId+1) + ".bin", snapshot_out, nPoints);    

                ++snapCount;
            }
        }
    }
}

void Modeling::compute_seismogram()
{
    dim3 grd(NTHREADS);
    dim3 blk((geometry->nrec + grd.x + 1) / grd.x);

    get_seismogram_GPU<<<grd,blk>>>(d_Ps, d_Vx, d_Vz, d_rIdx, d_rIdz, d_rkwPs, 
                                    d_seism_Ps, d_seism_Vx, d_seism_Vz, 
                                    geometry->nrec, timeId, tlag, nt, nzz);     
}

void Modeling::show_time_progress()
{
    if (timeId >= tlag)
    {
        if ((timeId - tlag) % (int)(nt / 10) == 0) 
        {
            show_information();
            
            int percent = (int)floorf((float)(timeId - tlag + 1) / (float)(nt) * 100.0f);  
            
            std::cout << "\nPropagation progress: " << percent << " % \n";
        }   
    }
}

void Modeling::export_seismograms()
{   
    cudaMemcpy(h_seism_Ps, d_seism_Ps, nt*geometry->nrec*sizeof(float), cudaMemcpyDeviceToHost);    
    cudaMemcpy(h_seism_Vx, d_seism_Vx, nt*geometry->nrec*sizeof(float), cudaMemcpyDeviceToHost);    
    cudaMemcpy(h_seism_Vz, d_seism_Vz, nt*geometry->nrec*sizeof(float), cudaMemcpyDeviceToHost);    

    std::string seismPs = seismogram_folder + "seismogram_Ps_nStations" + std::to_string(geometry->nrec) + "_nSamples" + std::to_string(nt) + "_shot_" + std::to_string(srcId+1) + ".bin";
    std::string seismVx = seismogram_folder + "seismogram_Vx_nStations" + std::to_string(geometry->nrec) + "_nSamples" + std::to_string(nt) + "_shot_" + std::to_string(srcId+1) + ".bin";
    std::string seismVz = seismogram_folder + "seismogram_Vz_nStations" + std::to_string(geometry->nrec) + "_nSamples" + std::to_string(nt) + "_shot_" + std::to_string(srcId+1) + ".bin";

    export_binary_float(seismPs, h_seism_Ps, nt*geometry->nrec);    
    export_binary_float(seismVx, h_seism_Vx, nt*geometry->nrec);    
    export_binary_float(seismVz, h_seism_Vz, nt*geometry->nrec);    
}

__global__ void time_set(float * T, int matsize)
{
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index < matsize) T[index] = 1e6f;
}

__global__ void time_init(float * T, float * S, float sx, float sz, float dx, 
                          float dz, int sIdx, int sIdz, int nzz, int nb)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;

    int zi = sIdz + (i - 1);
    int xi = sIdx + (j - 1);

    int index = zi + xi*nzz;

    T[index] = S[index] * sqrtf(powf((xi - nb)*dx - sx, 2.0f) + 
                                powf((zi - nb)*dz - sz, 2.0f));
}

__global__ void inner_sweep(float * T, float * S, int * sgnv, int * sgnt, int sgni, int sgnj, 
                            int x_offset, int z_offset, int xd, int zd, int nxx, int nzz, 
                            float dx, float dz, float dx2i, float dz2i)
{
    int element = blockIdx.x*blockDim.x + threadIdx.x;

    int i = z_offset + zd*element;
    int j = x_offset + xd*element;

    float Sref, t1, t2, t3;  

    if ((i > 0) && (i < nzz - 1) && (j > 0) && (j < nxx - 1))
    {
        int i1 = i - sgnv[sgni];
        int j1 = j - sgnv[sgnj];

        float tv = T[i - sgnt[sgni] + j*nzz];
        float te = T[i + (j - sgnt[sgnj])*nzz];
        float tev = T[(i - sgnt[sgni]) + (j - sgnt[sgnj])*nzz];

        float t1d1 = tv + dz*min(S[i1 + max(j - 1, 1)*nzz], S[i1 + min(j, nxx - 1)*nzz]); 
        float t1d2 = te + dx*min(S[max(i - 1, 1) + j1*nzz], S[min(i, nzz - 1) + j1*nzz]); 

        float t1D = min(t1d1, t1d2);

        t1 = t2 = t3 = 1e6f; 

        Sref = S[i1 + j1*nzz];

        if ((tv <= te + dx*Sref) && (te <= tv + dz*Sref) && (te - tev >= 0.0f) && (tv - tev >= 0.0f))
        {
            float ta = tev + te - tv;
            float tb = tev - te + tv;

            t1 = ((tb*dz2i + ta*dx2i) + sqrtf(4.0f*Sref*Sref*(dz2i + dx2i) - dz2i*dx2i*(ta - tb)*(ta - tb))) / (dz2i + dx2i);
        }
        else if ((te - tev <= Sref*dz*dz / sqrtf(dx*dx + dz*dz)) && (te - tev > 0.0f))
        {
            t2 = te + dx*sqrtf(Sref*Sref - ((te - tev) / dz)*((te - tev) / dz));
        }    
        else if ((tv - tev <= Sref*dx*dx / sqrt(dx*dx + dz*dz)) && (tv - tev > 0.0f))
        {
            t3 = tv + dz*sqrtf(Sref*Sref - ((tv - tev) / dx)*((tv - tev) / dx));
        }    

        float t2D = min(t1, min(t2, t3));

        T[i + j*nzz] = min(T[i + j*nzz], min(t1D, t2D));
    }
}

__global__ void apply_source(float * Txx, float * Tzz, float * skw, float * wavelet, int sIdx, int sIdz, int tId, int nzz, float dx, float dz)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;

    int zi = sIdz + (i - 3);
    int xi = sIdx + (j - 3);

    int index = zi + xi*nzz;
        
    Txx[index] += skw[i + j*DGS]*wavelet[tId] / (dx*dz);
    Tzz[index] += skw[i + j*DGS]*wavelet[tId] / (dx*dz);           
}

__global__ void solve_8E2T_velocity(float * Vx, float * Vz, float * Txx, float * Tzz, float * Txz, float * T, 
                                    float * B, float * damp1D, float * damp2D, float dx, float dz, float dt, 
                                    int tId, int tlag, int nxx, int nzz, int nb)
{
    const float FDM1 = 6.97545e-4f; 
    const float FDM2 = 9.57031e-3f; 
    const float FDM3 = 7.97526e-2f; 
    const float FDM4 = 1.19628906f; 

    const float inv_dx = 1.0f / dx;
    const float inv_dz = 1.0f / dz;

    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    const int i = (int)(index % nzz);
    const int j = (int)(index / nzz);
    
    const int bsi = i;
    const int ip1 = i+1, ip2 = i+2, ip3 = i+3, ip4 = i+4;
    const int im1 = i-1, im2 = i-2, im3 = i-3, im4 = i-4;

    const int bsj = j*nzz; 
    const int jp1 = (j+1)*nzz, jp2 = (j+2)*nzz, jp3 = (j+3)*nzz, jp4 = (j+4)*nzz;
    const int jm1 = (j-1)*nzz, jm2 = (j-2)*nzz, jm3 = (j-3)*nzz, jm4 = (j-4)*nzz;

    if ((T[index] < (float)(tId + tlag)*dt) && (index < nxx*nzz))
    {                
        if((i >= 4) && (i < nzz-4) && (j >= 4) && (j < nxx-4))
        {
            const float Bx = 0.5f*(B[bsi + bsj] + B[bsi + jp1]);
            const float Bz = 0.5f*(B[bsi + bsj] + B[ip1 + bsj]);

            const float dTxx_dx = (FDM1*(Txx[bsi + jm4] - Txx[bsi + jp3]) +
                                   FDM2*(Txx[bsi + jp2] - Txx[bsi + jm3]) +
                                   FDM3*(Txx[bsi + jm2] - Txx[bsi + jp1]) +
                                   FDM4*(Txx[bsi + bsj] - Txx[bsi + jm1])) * inv_dx;

            const float dTxz_dz = (FDM1*(Txz[im3 + bsj] - Txz[ip4 + bsj]) +
                                   FDM2*(Txz[ip3 + bsj] - Txz[im2 + bsj]) +
                                   FDM3*(Txz[im1 + bsj] - Txz[ip2 + bsj]) +
                                   FDM4*(Txz[ip1 + bsj] - Txz[bsi + bsj])) * inv_dz;

            const float dTxz_dx = (FDM1*(Txz[bsi + jm3] - Txz[bsi + jp4]) +
                                   FDM2*(Txz[bsi + jp3] - Txz[bsi + jm2]) +
                                   FDM3*(Txz[bsi + jm1] - Txz[bsi + jp2]) +
                                   FDM4*(Txz[bsi + jp1] - Txz[bsi + bsj])) * inv_dx;

            const float dTzz_dz = (FDM1*(Tzz[im4 + bsj] - Tzz[ip3 + bsj]) +
                                   FDM2*(Tzz[ip2 + bsj] - Tzz[im3 + bsj]) +
                                   FDM3*(Tzz[im2 + bsj] - Tzz[ip1 + bsj]) +
                                   FDM4*(Tzz[bsi + bsj] - Tzz[im1 + bsj])) * inv_dz;

            Vz[index] += dt*Bz*(dTxz_dx + dTzz_dz); 
            Vx[index] += dt*Bx*(dTxx_dx + dTxz_dz); 
        }

        float damper = get_boundary_damper(damp1D, damp2D, i, j, nxx, nzz, nb);

        Vx[index] *= damper;
        Vz[index] *= damper;

        Txx[index] *= damper;
        Tzz[index] *= damper;
        Txz[index] *= damper;
    }
}

__global__ void solve_8E2T_pressure(float * Vx, float * Vz, float * Txx, float * Tzz, float * Txz, float * Ps, 
                                    float * T, float * L, float * M, int tId, int tlag, float dx, float dz, 
                                    float dt, int nxx, int nzz)
{
    const float FDM1 = 6.97545e-4f; 
    const float FDM2 = 9.57031e-3f; 
    const float FDM3 = 7.97526e-2f; 
    const float FDM4 = 1.19628906f; 

    const float inv_dx = 1.0f / dx;
    const float inv_dz = 1.0f / dz;

    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    const int i = (int)(index % nzz);
    const int j = (int)(index / nzz);
    
    const int bsi = i;
    const int ip1 = i+1, ip2 = i+2, ip3 = i+3, ip4 = i+4;
    const int im1 = i-1, im2 = i-2, im3 = i-3, im4 = i-4;

    const int bsj = j*nzz; 
    const int jp1 = (j+1)*nzz, jp2 = (j+2)*nzz, jp3 = (j+3)*nzz, jp4 = (j+4)*nzz;
    const int jm1 = (j-1)*nzz, jm2 = (j-2)*nzz, jm3 = (j-3)*nzz, jm4 = (j-4)*nzz;

    if ((T[index] < (float)(tId + tlag)*dt) && (index < nxx*nzz))
    {                
        if((i >= 4) && (i < nzz-4) && (j >= 4) && (j < nxx-4))
        {
            const float M_1 = M[ip1 + jp1];
            const float M_2 = M[bsi + jp1];
            const float M_3 = M[ip1 + bsj];
            const float M_4 = M[bsi + bsj];

            const float Mxz = 4.0f / (1.0f/M_1 + 1.0f/M_2 + 1.0f/M_3 + 1.0f/M_4);

            const float dVx_dx = (FDM1*(Vx[bsi + jm3] - Vx[bsi + jp4]) +
                                  FDM2*(Vx[bsi + jp3] - Vx[bsi + jm2]) +
                                  FDM3*(Vx[bsi + jm1] - Vx[bsi + jp2]) +
                                  FDM4*(Vx[bsi + jp1] - Vx[bsi + bsj])) * inv_dx;

            const float dVx_dz = (FDM1*(Vx[im4 + bsj] - Vx[ip3 + bsj]) +
                                  FDM2*(Vx[ip2 + bsj] - Vx[im3 + bsj]) +
                                  FDM3*(Vx[im2 + bsj] - Vx[ip1 + bsj]) +
                                  FDM4*(Vx[bsi + bsj] - Vx[im1 + bsj])) * inv_dz;

            const float dVz_dx = (FDM1*(Vz[bsi + jm4] - Vz[bsi + jp3]) +
                                  FDM2*(Vz[bsi + jp2] - Vz[bsi + jm3]) +
                                  FDM3*(Vz[bsi + jm2] - Vz[bsi + jp1]) +
                                  FDM4*(Vz[bsi + bsj] - Vz[bsi + jm1])) * inv_dx;

            const float dVz_dz = (FDM1*(Vz[im3 + bsj] - Vz[ip4 + bsj]) +
                                  FDM2*(Vz[ip3 + bsj] - Vz[im2 + bsj]) +
                                  FDM3*(Vz[im1 + bsj] - Vz[ip2 + bsj]) +
                                  FDM4*(Vz[ip1 + bsj] - Vz[bsi + bsj])) * inv_dz;

            Txx[index] += dt*((L[index] + 2.0f*M[index])*dVx_dx + L[index]*dVz_dz);
            Tzz[index] += dt*((L[index] + 2.0f*M[index])*dVz_dz + L[index]*dVx_dx);
            Txz[index] += dt*Mxz*(dVx_dz + dVz_dx);

            Ps[index] = -0.5f*(Txx[index] + Tzz[index]);
        }
    }
}

__global__ void get_seismogram_GPU(float * Ps, float * Vx, float * Vz, int * rIdx, int * rIdz, float * rkw, 
                                   float * seism_Ps, float * seism_Vx, float * seism_Vz, int nrec, int tId, 
                                   int tlag, int nt, int nzz)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if ((index < nrec) && (tId >= tlag))
    {
        seism_Ps[(tId - tlag) + index*nt] = 0.0f;
        seism_Vx[(tId - tlag) + index*nt] = 0.0f;
        seism_Vz[(tId - tlag) + index*nt] = 0.0f;

        for (int j = 0; j < DGS; j++)
        {
            int xi = rIdx[index] + j - 3;

            for (int i = 0; i < DGS; i++)
            {
                int zi = rIdz[index] + i - 3;

                seism_Ps[(tId - tlag) + index*nt] += rkw[i + j*DGS + index*DGS*DGS]*Ps[zi + xi*nzz];
                seism_Vx[(tId - tlag) + index*nt] += rkw[i + j*DGS + index*DGS*DGS]*Vx[zi + xi*nzz];
                seism_Vz[(tId - tlag) + index*nt] += rkw[i + j*DGS + index*DGS*DGS]*Vz[zi + xi*nzz];
            }
        }
    }
}

__device__ float get_boundary_damper(float * d1D, float * d2D, int i, int j, int nxx, int nzz, int nb)
{
    float damper;

    // global case
    if ((i >= nb) && (i < nzz - nb) && (j >= nb) && (j < nxx - nb))
    {
        damper = 1.0f;
    }

    // 1D damping
    else if ((i >= 0) && (i < nb) && (j >= nb) && (j < nxx - nb)) 
    {
        damper = d1D[i];
    }         
    else if ((i >= nzz - nb) && (i < nzz) && (j >= nb) && (j < nxx - nb)) 
    {
        damper = d1D[nb - (i - (nzz - nb)) - 1];
    }         
    else if ((i >= nb) && (i < nzz - nb) && (j >= 0) && (j < nb)) 
    {
        damper = d1D[j];
    }
    else if ((i >= nb) && (i < nzz - nb) && (j >= nxx - nb) && (j < nxx)) 
    {
        damper = d1D[nb - (j - (nxx - nb)) - 1];
    }

    // 2D damping 
    else if ((i >= 0) && (i < nb) && (j >= 0) && (j < nb))
    {
        damper = d2D[i + j*nb];
    }
    else if ((i >= nzz - nb) && (i < nzz) && (j >= 0) && (j < nb))
    {
        damper = d2D[nb - (i - (nzz - nb)) - 1 + j*nb];
    }
    else if((i >= 0) && (i < nb) && (j >= nxx - nb) && (j < nxx))
    {
        damper = d2D[i + (nb - (j - (nxx - nb)) - 1)*nb];
    }
    else if((i >= nzz - nb) && (i < nzz) && (j >= nxx - nb) && (j < nxx))
    {
        damper = d2D[nb - (i - (nzz - nb)) - 1 + (nb - (j - (nxx - nb)) - 1)*nb];
    }

    return damper;
}
