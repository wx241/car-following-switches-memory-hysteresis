// The library's tests, registered at compile time and run in order. The exit code is the number of failed tests.
#include "runner.hpp"
#include "test_band_rules.hpp"
#include "test_counts.hpp"
#include "test_coverage.hpp"
#include "test_delay_buffer.hpp"
#include "test_episode_format.hpp"
#include "test_observed_accel.hpp"
#include "test_episode_list.hpp"
#include "test_gazis_herman_rothery.hpp"
#include "test_gipps.hpp"
#include "test_helly.hpp"
#include "test_newell.hpp"
#include "test_ni.hpp"
#include "test_optimal_velocity.hpp"
#include "test_rate_controls.hpp"
#include "test_rate_ni.hpp"
#include "test_rate_pairs.hpp"
#include "test_rate_pieces.hpp"
#include "test_reflection.hpp"
#include "test_rest.hpp"
#include "test_w99.hpp"

#include <cstddef>

namespace car_following::testing {

using all_tests = type_list<
    test_reflected_parameters,
    test_reflected_parameters_newell_helly_ni,
    test_delay_buffer_reads,
    test_delay_push_timing,
    test_delay_capacity_at_highest_rate,
    test_episode_twin_versions,
    test_episode_version_2_refusals,
    test_gradient_frame_rate,
    test_initial_accel_rule,
    test_gipps_step_is_wilson_map,
    test_gipps_uniform_flow,
    test_gipps_minimum_is_continuous,
    test_gipps_negative_safe_speed,
    test_gipps_condition_at_corners,
    test_gipps_draw_penalty_refusal,
    test_gipps_recorded_leader,
    test_gipps_non_finite_leader,
    test_ghr_linear_without_delay,
    test_ghr_linear_delayed_closed_form,
    test_ghr_first_integral,
    test_ghr_zero_speed_absorbing,
    test_ghr_collision_and_guards,
    test_ghr_refusals,
    test_ghr_non_finite_counted,
    test_ovm_matches_fvdm,
    test_ovm_equilibrium,
    test_newell_shifted_trajectory,
    test_newell_cap_at_V,
    test_newell_floor_after_cut_in,
    test_newell_equilibrium,
    test_newell_start_and_jump,
    test_newell_refusals,
    test_helly_method_of_steps,
    test_helly_equilibrium,
    test_helly_recursion,
    test_helly_refusals,
    test_ni_floor_out_of_equilibrium,
    test_ni_equilibrium,
    test_ni_settling,
    test_ni_refusals,
    test_ni_recursion,
    test_rest_is_interval_valued,
    test_ghr_counts_recounted,
    test_gipps_counts_recounted,
    test_helly_ni_counts_recounted,
    test_newell_counts_recounted,
    test_new_comparisons_through_policy,
    test_episode_list_file,
    test_episode_list_refusals,
    test_scoring_stride_line,
    test_rate_cosine_leader,
    test_rate_position_is_integral,
    test_rate_recorded_leader,
    test_rate_sequences,
    test_rate_window_statistics,
    test_rate_window_regimes,
    test_rate_loop_area_sign,
    test_rate_pair_areas,
    test_rate_cycles_equal_weight,
    test_rate_records_file,
    test_rate_vectors_file,
    test_rate_sign_only,
    test_rate_float_instance_bits,
    test_rate_check_collision,
    test_rate_ovm_single_valued,
    test_rate_matching_band_interval,
    test_rate_ovm_lag,
    test_rate_band_loops,
    test_rate_laval_leclercq,
    test_rate_own_oscillation,
    test_rate_ring,
    test_rate_recorded_replay,
    test_rate_comparisons_through_policy,
    test_rate_ni_float_instance_bits,
    test_rate_ni_carried_kernel_bits,
    test_rate_ni_double_rest,
    test_rate_ni_rest,
    test_rate_ni_jobs,
    test_band_newell_is_coasting_band,
    test_band_jumps_at_edges,
    test_band_gradient,
    test_band_loop_area,
    test_w99_known_accelerations,
    test_w99_faster_never_accelerates,
    test_w99_rest_range,
    test_w99_kernels_agree,
    test_w99_blend_smooths_edges>;

} // namespace car_following::testing

auto main() -> int
{
    const auto failed = car_following::testing::run_tests(car_following::testing::all_tests{});
    return static_cast<int>(failed);
}
