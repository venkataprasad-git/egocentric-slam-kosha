// ROS-free OpenVINS runner for LaMAria frames exported by egoslam (src/io/export_frames.py).
//
// usage: run_lamaria <estimator_config.yaml> <frames_dir> <imu.csv> <out_prefix> [blur.csv]
//   frames_dir: cam0/<t_ns>.jpg, cam1/<t_ns>.jpg, times_cam0.txt, times_cam1.txt
//   imu.csv:    t_ns,wx,wy,wz,ax,ay,az   (imu-right frame)
//   blur.csv:   t_ns,cam,blur_px          (predicted blur per frame; used by the blur gate)
// env: OV_ROT_PRIOR=1  OV_BLUR_GATE=<px>  OV_NUM_CAMS=1|2
// outputs: <out_prefix>.txt (t_ns tx ty tz qx qy qz qw, world_from_imu) and <out_prefix>.log.csv
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "state/State.h"
#include "track/TrackHooks.h"
#include "types/IMU.h"
#include "types/PoseJPL.h"
#include "utils/quat_ops.h"
#include "utils/sensor_data.h"

using namespace ov_msckf;

static std::vector<long long> read_times(const std::string &p) {
  std::vector<long long> t;
  std::ifstream f(p);
  long long x;
  while (f >> x)
    t.push_back(x);
  return t;
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "usage: run_lamaria cfg frames imu.csv out_prefix [blur.csv]\n";
    return 1;
  }
  std::string cfg = argv[1], frames = argv[2], imu_csv = argv[3], out = argv[4];
  auto &H = ov_core::track_hooks();
  H.use_rot_prior = getenv("OV_ROT_PRIOR") && atoi(getenv("OV_ROT_PRIOR")) > 0;
  H.blur_gate_px = getenv("OV_BLUR_GATE") ? atof(getenv("OV_BLUR_GATE")) : 0.0;
  int ncams = getenv("OV_NUM_CAMS") ? atoi(getenv("OV_NUM_CAMS")) : 2;
  int stride = getenv("OV_STRIDE") ? std::max(1, atoi(getenv("OV_STRIDE"))) : 1;  // 2 => 10 FPS
  for (size_t c = 0; c < 2; c++) {
    H.R_curr_prev[c] = Eigen::Matrix3d::Identity();
    H.R_valid[c] = false;
    H.blur_curr[c] = H.blur_last[c] = 0;
    H.stats[c] = {0, 0, 0, 0};
  }

  auto parser = std::make_shared<ov_core::YamlParser>(cfg);
  VioManagerOptions params;
  params.print_and_load(parser);
  params.use_multi_threading_subs = false;
  params.state_options.num_cameras = ncams;
  auto sys = std::make_shared<VioManager>(params);

  // IMU
  std::vector<ov_core::ImuData> imu;
  {
    std::ifstream f(imu_csv);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#' || line[0] == 't')
        continue;
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream ss(line);
      long long t;
      ov_core::ImuData d;
      ss >> t >> d.wm(0) >> d.wm(1) >> d.wm(2) >> d.am(0) >> d.am(1) >> d.am(2);
      d.timestamp = t * 1e-9;
      imu.push_back(d);
    }
  }
  // blur
  std::map<long long, std::array<double, 2>> blur;
  if (argc > 5) {
    std::ifstream f(argv[5]);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == 't')
        continue;
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream ss(line);
      long long t;
      int c;
      double b;
      ss >> t >> c >> b;
      blur[t][c] = b;
    }
  }
  auto t0 = read_times(frames + "/times_cam0.txt");
  auto t1 = read_times(frames + "/times_cam1.txt");
  printf("[HOOKS] runner sees hooks at %p\n", (void*)&H);
  std::cout << "imu " << imu.size() << " frames " << t0.size() << " rot_prior " << H.use_rot_prior << " blur_gate " << H.blur_gate_px
            << " cams " << ncams << std::endl;

  std::ofstream ftraj(out + ".txt"), flog(out + ".log.csv");
  flog << "t,init,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,n_slam,att0,ok0,good0,new0,att1,ok1,good1,new1,prior_deg0\n";
  size_t ii = 0, j1 = 0;
  double t_prev = -1;
  for (size_t k = 0; k < t0.size(); k += stride) {
    double ti = t0[k] * 1e-9;
    while (ii < imu.size() && imu[ii].timestamp <= ti + 0.02)
      sys->feed_measurement_imu(imu[ii++]);
    // rotation prior from gyro between previous and current frame (bias from the filter if available)
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    auto st = sys->get_state();
    if (sys->initialized())
      bg = st->_imu->bias_g();
    double prior_deg = 0;
    if (t_prev > 0) {
      Eigen::Matrix3d R_I = Eigen::Matrix3d::Identity();  // R_{I_prev, I_curr}
      for (size_t q = 1; q < imu.size(); q++) {
        double a = std::max(imu[q - 1].timestamp, t_prev), b = std::min(imu[q].timestamp, ti);
        if (b <= a)
          continue;
        if (imu[q - 1].timestamp > ti)
          break;
        R_I = R_I * ov_core::exp_so3((0.5 * (imu[q - 1].wm + imu[q].wm) - bg) * (b - a));
      }
      for (size_t c = 0; c < (size_t)ncams; c++) {
        Eigen::Matrix3d R_CI = st->_calib_IMUtoCAM.at(c)->Rot();  // R_ItoC
        H.R_curr_prev[c] = R_CI * R_I.transpose() * R_CI.transpose();
        H.R_valid[c] = true;
      }
      prior_deg = Eigen::AngleAxisd(R_I).angle() * 180.0 / M_PI;
    }
    // images
    ov_core::CameraData msg;
    msg.timestamp = ti;
    for (int c = 0; c < ncams; c++) {
      long long tc = t0[k];
      if (c == 1) {
        while (j1 + 1 < t1.size() && std::llabs(t1[j1 + 1] - t0[k]) <= std::llabs(t1[j1] - t0[k]))
          j1++;
        tc = t1[j1];
      }
      cv::Mat im = cv::imread(frames + "/cam" + std::to_string(c) + "/" + std::to_string(tc) + ".jpg", cv::IMREAD_GRAYSCALE);
      if (im.empty()) {
        std::cerr << "missing frame " << tc << std::endl;
        return 2;
      }
      msg.sensor_ids.push_back(c);
      msg.images.push_back(im);
      msg.masks.push_back(cv::Mat::zeros(im.rows, im.cols, CV_8UC1));
      auto it = blur.find(t0[k]);
      H.blur_curr[c] = it != blur.end() ? it->second[c] : 0.0;
    }
    sys->feed_measurement_camera(msg);
    t_prev = ti;

    st = sys->get_state();
    bool init = sys->initialized();
    if (init) {
      Eigen::Matrix3d R_GtoI = st->_imu->Rot();
      Eigen::Quaterniond q(R_GtoI.transpose());  // world_from_imu
      Eigen::Vector3d p = st->_imu->pos();
      ftraj << t0[k] << std::setprecision(9) << std::fixed << " " << p(0) << " " << p(1) << " " << p(2) << " " << q.x() << " " << q.y()
            << " " << q.z() << " " << q.w() << "\n";
    }
    Eigen::Vector3d v = init ? st->_imu->vel() : Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = init ? st->_imu->bias_a() : Eigen::Vector3d::Zero();
    flog << t0[k] << "," << init << "," << v(0) << "," << v(1) << "," << v(2) << "," << bg(0) << "," << bg(1) << "," << bg(2) << "," << ba(0)
         << "," << ba(1) << "," << ba(2) << "," << st->_features_SLAM.size();
    for (size_t c = 0; c < 2; c++)
      for (int z = 0; z < 4; z++)
        flog << "," << H.stats[c][z];
    flog << "," << prior_deg << "\n";
  }
  std::cout << "done " << out << std::endl;
  return 0;
}
