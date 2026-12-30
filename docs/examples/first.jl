# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
using WaveBifurcations

sys = kawahara_spatial_system(; nu = 1.0, gamma = 0.0)
nf = hamiltonian_hopf_normal_form(sys, zeros(4), [2.0])
err_q2 = abs(nf.q2 - (-19 / 18))
@assert nf.focusing && err_q2 < 1e-13
println("k0 = ", nf.k0, ", q1 = ", nf.q1, ", q2 = ", round(nf.q2; digits = 12),
        ", focusing = ", nf.focusing, ", err_q2 = ", round(err_q2; sigdigits = 3))
