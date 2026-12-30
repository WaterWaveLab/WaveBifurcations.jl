<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Contributing to WaveBifurcations.jl

Contributions that improve mathematical accuracy, numerical reliability, documentation clarity, or benchmark coverage are welcome through issues and pull requests at https://github.com/WaterWaveLab/WaveBifurcations.jl.

## Standards for changes

Every mathematical formula, normal-form coefficient, or numerical benchmark must be traced to a verified published source or proved directly in the technical manual. Code changes must preserve generic floating-point precision (`Float32`, `Float64`, `Double64`, and `BigFloat`), interoperate cleanly with `WaterWaveBase`, `WaveContinuation`, and `WaveOrbits`, and pass the full verification suite (`make test`) and all standalone tutorials (`make tutorials`) on Julia 1.10 and later.

## Licensing

By submitting a pull request, you agree to license your contributions under the GNU Affero General Public License v3.0 only (`AGPL-3.0-only`) and permit commercial relicensing alongside the rest of the library as described in `COMMERCIAL.md`.
