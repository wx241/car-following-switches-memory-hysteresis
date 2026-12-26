// The settings of the kernels, as one value passed to them.
//
// Each default leaves the models in their plain form:
//   idm_step_width       the width of the gate of the intelligent driver model with a step; 0 is a hard switch
//   w99_blend_width      the width of the gates of the blended Wiedemann 99 models; 0 gives the hard switches
//   w99_sumo_memoryless  SUMO's Wiedemann 99 without the memory of its regime of following
//   w99_sumo_sign_width  the width of the gate on the sign of the held acceleration in the blended SUMO model;
//                        a negative value means a tenth of the blend width
//   ar_residual_stride   the number of frames between the residuals of the autoregressive objective
//   ar_substeps          the number of sub-steps per frame
// Two bounds, alpha's upper bound in the full velocity difference model and the half-width of the box of the error
// model's coefficients, are passed where the bounds are built.
#pragma once

#include <cstddef>

namespace car_following {

struct settings {
    float idm_step_width = 0.0f;
    float w99_blend_width = 0.0f;
    bool w99_sumo_memoryless = false;
    float w99_sumo_sign_width = -1.0f;
    std::size_t ar_residual_stride = 1;
    std::size_t ar_substeps = 1;
};

} // namespace car_following
