"""Patch OpenVINS v2.7 TrackKLT (monocular path) with:
  1. gyro rotation prior for KLT initial flow  (hooks.use_rot_prior)
  2. blur gate: skip new-feature detection on frames with predicted blur > hooks.blur_gate_px
  3. per-camera per-frame track statistics (attempted, klt_ok, good, new)
All behaviour is OFF by default, so the patched binary reproduces stock OpenVINS unless enabled.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])  # .../open_vins
klt = root / 'ov_core/src/track/TrackKLT.cpp'
s = klt.read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, f'anchor not unique/found: {old[:80]!r} (count={s.count(old)})'
    s = s.replace(old, new)


rep('#include "TrackKLT.h"', '#include "TrackKLT.h"\n#include "TrackHooks.h"\nnamespace ov_core {\nTrackHooks &track_hooks() {\n  static TrackHooks h;\n  return h;\n}\n} // namespace ov_core')

# (2) blur gate on top-off detection (detection runs on the *previous* image)
rep('''  perform_detection_monocular(img_pyramid_last[cam_id], img_mask_last[cam_id], pts_left_old, ids_left_old);
''', '''  {
    auto &H = track_hooks();
    bool gate = H.blur_gate_px > 0 && H.blur_last[cam_id] > H.blur_gate_px && (int)pts_left_old.size() >= H.min_tracks_keep;
    if (!gate)
      perform_detection_monocular(img_pyramid_last[cam_id], img_mask_last[cam_id], pts_left_old, ids_left_old);
  }
''')

# (1) rotation prior: x_curr ~ K R_curr_prev K^-1 x_prev (exact for pure rotation)
rep('''  std::vector<cv::KeyPoint> pts_left_new = pts_left_old;

  // Lets track temporally
  perform_matching(img_pyramid_last[cam_id], imgpyr,''', '''  std::vector<cv::KeyPoint> pts_left_new = pts_left_old;
  {
    auto &H = track_hooks();
    if (H.use_rot_prior && H.R_valid[cam_id]) {
      const Eigen::Matrix3d &R = H.R_curr_prev[cam_id];
      for (auto &kp : pts_left_new) {
        cv::Point2f n = camera_calib.at(cam_id)->undistort_cv(kp.pt);
        Eigen::Vector3d b2 = R * Eigen::Vector3d(n.x, n.y, 1.0);
        if (b2(2) < 0.2)
          continue;
        cv::Point2f p = camera_calib.at(cam_id)->distort_cv(cv::Point2f((float)(b2(0) / b2(2)), (float)(b2(1) / b2(2))));
        if (p.x >= 0 && p.y >= 0 && p.x < img.cols && p.y < img.rows)
          kp.pt = p;
      }
    }
  }

  // Lets track temporally
  perform_matching(img_pyramid_last[cam_id], imgpyr,''')

# (3) statistics, recorded just before the state is moved forward (monocular path only)
rep('''  // Move forward in time
  {
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last[cam_id] = img;''', '''  {
    auto &H = track_hooks();
    int nok = 0;
    for (auto m : mask_ll)
      nok += (int)m;
    static bool once = false;
    if (!once) { once = true; printf("[HOOKS] TrackKLT sees hooks at %p prior=%d\\n", (void*)&H, (int)H.use_rot_prior); }
    H.stats[cam_id] = {(int)pts_left_old.size(), nok, (int)good_left.size(), (int)pts_left_old.size() - pts_before_detect};
    H.blur_last[cam_id] = H.blur_curr[cam_id];
  }

  // Move forward in time
  {
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last[cam_id] = img;''')
rep('''  // Either call our stereo or monocular version''', '''  { static int nd = 0; if (nd++ < 2) { printf("[DISPATCH] num_images=%zu use_stereo=%d\\n", num_images, (int)use_stereo); fflush(stdout); } }
  // Either call our stereo or monocular version''')
klt.write_text(s)

(root / 'ov_core/src/track/TrackHooks.h').write_text('''#pragma once
// Experiment hooks shared between the LaMAria runner and TrackKLT (single process).
#include <Eigen/Eigen>
#include <array>
#include <map>
namespace ov_core {
struct TrackHooks {
  bool use_rot_prior = false;
  double blur_gate_px = 0.0;
  int min_tracks_keep = 15;  // never gate detection if we would be left with fewer tracks than this
  std::map<size_t, Eigen::Matrix3d> R_curr_prev;
  std::map<size_t, bool> R_valid;
  std::map<size_t, double> blur_curr, blur_last;
  std::map<size_t, std::array<int, 4>> stats;  // attempted, klt+ransac ok, good (in-bounds, unmasked), newly detected
};
TrackHooks &track_hooks();  // defined once in TrackKLT.cpp (inside libov_core) so all DSOs share it
} // namespace ov_core
''')

cm = root / 'ov_msckf/cmake/ROS1.cmake'
c = cm.read_text()
if 'run_lamaria' not in c:
    c += '''
add_executable(run_lamaria src/run_lamaria.cpp)
target_link_libraries(run_lamaria ov_msckf_lib ${thirdparty_libraries})
'''
    cm.write_text(c)
print('patched OK')
