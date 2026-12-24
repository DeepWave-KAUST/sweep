"""The header of every data set: what a user has to know before modelling it.

Like the text header of a SEG-Y file, but with fixed card names, so that a card can also be looked up
(``d["header"]["processing"]``). A fact that the source does not give is written as "not stated".
"""

from __future__ import annotations

from sweep.datasets.registry import Header

_CORRELATED = ("Vibroseis, correlated with the sweep: the wavelet is close to the zero-phase autocorrelation of the "
               "sweep, so an arrival peaks at its travel time and starts before it. No wavelet is returned.")
_FORGE = {
    "processing": "Correlated with the sweep, otherwise field records: ground roll is not removed. Dead channels are zero and False in `live`.",
    "source": _CORRELATED,
    "units": "Positions and elevations in m, vrms in m/s. Amplitude unit not stated.",
}
_SUBRIDGE_SOURCE = "Synthetic: a mid-ocean ridge between two subduction zones, 80 x 40 degrees, 0-660 km deep."

HEADERS = {
    ("marmousi", "2d-demo"): Header({
        "content": "Synthetic model, 17 km x 3.5 km, resampled to 12.5 m: vp, vs or rho; true, smooth or linear.",
        "units": "vp and vs in m/s, rho in kg/m3.",
        "notes": "450 m of water on top (vs = 0). The slowest cells, 1028 m/s, are gas sands, not water.",
    }),
    ("marmousi", "2d-acoustic"): Header({
        "content": "Synthetic model, 17 km x 3.5 km at 1.25 m: vp only.",
        "units": "vp in m/s.",
        "notes": "450 m of water on top. The slowest cells, 1028 m/s, are gas sands, not water. `geometry` is a "
                 "suggested layout, not a survey.",
    }),
    ("marmousi2", "2d-elastic"): Header({
        "content": "Synthetic elastic model, 17 km x 3.5 km at 1.25 m: vp, vs, rho.",
        "units": "vp and vs in m/s, rho in g/cm3 (the marmousi demo has kg/m3).",
        "notes": "450 m of water on top, where vs = 0.",
    }),
    ("overthrust", "2d-demo"): Header({
        "content": "Synthetic model, a 2-D slice of 20 km x 4.7 km at 25 m: vp, true or smooth.",
        "units": "vp in m/s.",
    }),
    ("overthrust", "3d-acoustic"): Header({
        "content": "Synthetic model, 20 km x 20 km x 4.7 km at 25 m: vp only.",
        "units": "vp in m/s.",
    }),
    ("seg-eage-salt", "3d-acoustic"): Header({
        "content": "Synthetic model, 13.5 km x 13.5 km x 4.2 km at 20 m: vp only.",
        "units": "vp in m/s.",
        "notes": "Water on top; the salt is the 4482 m/s body.",
    }),
    ("bp-2004", "2d-acoustic"): Header({
        "content": "Synthetic model, 67 km x 12 km: vp only. The shot gathers of the benchmark are not included.",
        "units": "vp in m/s.",
        "notes": "Water on top. The cells are not square: dz 6.25 m, dx 12.5 m.",
    }),
    ("bp-2007-tti", "2d-tti"): Header({
        "content": "Synthetic TTI model, 79 km x 11 km at 6.25 m: vp, epsilon, delta, theta. The shot gathers of the "
                   "benchmark are not included.",
        "units": "vp in m/s, theta in degrees, epsilon and delta without unit.",
        "notes": "Water on top. Water and salt are isotropic. There is no vs and no rho.",
    }),
    ("hess-vti", "2d-vti"): Header({
        "content": "Synthetic VTI model, 1500 x 3617 cells: vp, epsilon, delta.",
        "units": "vp in m/s, converted from ft/s; epsilon and delta without unit.",
        "notes": "The cell size, 25 ft (7.62 m), is the widely used value.",
    }),
    ("chevron-fwi-2014", "2d-elastic-data"): Header({
        "content": "Synthetic marine records of a 2-D isotropic elastic model that was never released: 1600 shots, "
                   "with a starting vp and one well log. No true model.",
        "acquisition": "Streamer, 321 hydrophones, offsets 0-8000 m; source and receivers 15 m deep.",
        "processing": "None: records as computed, with surface multiples and ghosts.",
        "source": "`wavelet` is a far-field wavelet without ghost.",
        "units": "Positions in m, vp in m/s. Amplitude unit not stated.",
        "notes": "Water velocity 1510 m/s. The receivers of the last shots lie beyond the starting model.",
    }),
    ("viking", "2d-marine-data"): Header({
        "content": "Marine field records, North Sea: 1001 shots and the source signature. No velocity model.",
        "acquisition": "Streamer, 120 channels, offsets 262-3237 m; source 6 m and receivers 10 m deep.",
        "processing": "None known: the SEG-Y header lists no processing. The records hold surface multiples and ghosts.",
        "source": "`wavelet` is the far-field signature at 1 ms, not at the 4 ms of the data; it starts 0.03 s into "
                  "its trace. It holds the source ghost: its two peaks are 8 ms apart, the two-way time from 6 m to "
                  "the surface.",
        "units": "Positions in m. Amplitude unit not stated.",
        "notes": "The SEG-Y headers leave the source depth at zero; 6 m is the acquisition value.",
    }),
    ("utah-forge", "2d-land-data"): Header({
        "content": "Land field records, Utah: 166 shots on two lines, and the RMS velocity of the 3-D survey. No true "
                   "model and no starting model.",
        "acquisition": "Vibroseis, 161 channels at 25 m, offsets to 3.95 km, elevation 1513-2045 m.",
        **_FORGE,
        "notes": "60 Hz mains noise. The lines are not straight and the ground is not flat.",
    }),
    ("utah-forge", "3d-land-data"): Header({
        "content": "Land field records, Utah: 1106 shots of a 3-D survey, and its RMS velocity. No true model and no "
                   "starting model.",
        "acquisition": "Vibroseis, one fixed spread of 1741 channels, offsets to about 6 km, elevation 1580-1801 m.",
        **_FORGE,
        "notes": "The ground is not flat.",
    }),
    ("poland-line-001", "2d-land-data"): Header({
        "content": "Land field records, Poland: 251 shots of a 19 km line. No true model and no starting model.",
        "acquisition": "Vibroseis, 282 channels at 25 m, split spread, offsets to 3.5 km, elevation 41-73 m. Each "
                       "channel sums 24 geophones (10 Hz) over 25 m, which weakens slow waves.",
        "processing": "Correlated with the sweep, otherwise field records: ground roll is not removed. The statics are "
                      "returned, not applied.",
        "source": _CORRELATED + " Sweep: 8-95 Hz up, 15 s, +3 dB per octave.",
        "units": "Positions and elevations in m, statics in s. Amplitude unit not stated.",
        "notes": "Shots lie up to 214 m beside the line: use the positions, not the station numbers.",
    }),
    ("kentland", "2d-land-data"): Header({
        "content": "Land field records, Kentland impact structure, Indiana: 1298 shots of a 4.5 km line. No velocity "
                   "model.",
        "acquisition": "Vibroseis, 240 channels (216 for 56 shots) at about 4 m, single 14 Hz geophones, shots about "
                       "8.5 m apart, offsets to 1.2 km, elevation 213-237 m.",
        "processing": "Correlated with a synthetic sweep, and the sweeps of each station stacked; otherwise field "
                      "records: ground roll is not removed.",
        "source": _CORRELATED + " Sweep: 12-150 Hz up, linear, 15 s; 12-120 Hz for the first layout.",
        "units": "Positions and elevations in m (UTM 16N, NAD83). Amplitude unit not stated.",
        "notes": "The release mentions coherent noise of the vibrator near 70 Hz. A channel without a trace or a surveyed "
                 "position is zero in `data` and False in `live`.",
    }),
    ("sudbury-ln182", "2d-land-data"): Header({
        "content": "Land field records, Sudbury Structure, Ontario (Metal Earth): 500 shots. No velocity model.",
        "acquisition": "Vibroseis, 1364 single 5 Hz geophones about 12.5 m apart, all live for every shot, offsets to "
                       "15.7 km, elevation 293-326 m.",
        "processing": "Correlated with the sweep, otherwise field records: ground roll is not removed. The headers hold no "
                      "statics.",
        "source": _CORRELATED + " Sweep: 5-120 Hz up, linear, 28 s.",
        "units": "Positions and elevations in m (UTM 17N, NAD83). Amplitude unit not stated.",
        "notes": "The published shots cover 3 km at the north end of the line, not all of the 1500 of the survey. "
                 "In a single gather the arrivals are clear to about 2 km; farther out, noise covers most receivers. "
                 "The line is crooked. A receiver that a shot lacks is "
                 "zero in `data` and False in `live`.",
    }),
    ("romanche", "2d-marine-data"): Header({
        "content": "Marine field records, Romanche transform fault, equatorial Atlantic: 3568 shots of a 223 km line. "
                   "No velocity model.",
        "acquisition": "Streamer, 964 channels at 12.5 m, offsets 0.24-12.1 km; source 15 m and streamer 30 m deep, "
                       "water 1.7-6.8 km deep.",
        "processing": "Noise attenuation, streamer deghosting, debubble, zero phase, receiver motion correction, group "
                      "forming to 12.5 m, resampling to 8 ms, removal of the surface multiples (2-D GSMP and Radon).",
        "source": "Zero phase after processing, so an arrival peaks at its travel time and starts before it. No "
                  "wavelet is returned: estimate it from the data. Whether it still holds the source ghost is not "
                  "stated.",
        "units": "Positions and depths in m (UTM 28S, WGS84). Amplitude unit not stated.",
        "notes": "Removing multiples also changes amplitudes. The numbers of shot points have a few gaps.",
    }),
    ("subridge", "3d-global-model"): Header({
        "content": _SUBRIDGE_SOURCE + " 21 elastic constants and density; no vp.",
        "units": "Elastic constants in Pa, rho in kg/m3, depth in m, latitude and longitude in degrees.",
        "notes": "`resolution=\"low\"` is not a decimation of the full model, and has other longitudes.",
    }),
    ("subridge", "3d-global-data"): Header({
        "content": _SUBRIDGE_SOURCE + " Records of 40 events at 1302 stations, one hour, components Z, R, T.",
        "processing": "None: records as computed with SPECFEM3D_GLOBE.",
        "source": "Moment tensors, in `geometry`.",
        "units": "Depth in m, latitude and longitude in degrees, moment tensor in N m. Record unit not "
                 "stated here: see the publisher's page.",
        "notes": "Low-pass above about 10 s period: shorter periods are numerical noise.",
    }),
}
