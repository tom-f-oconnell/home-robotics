// RTAB-Map (https://github.com/introlab/rtabmap, BSD) behind a pipe, so that our Python code can use it without ROS.
//
// Each request on stdin is one line of text, and for "add" the raw pictures after it; each answer on stdout is one line.
//   param KEY VALUE                 before "open"
//   open DB new|extend|locate       a new map, go on with one, or only find the way in it
//   add ID STAMP W H FX FY CX CY  LOCAL(12)  X Y YAW  SXY SYAW  + W*H*3 bytes BGR + W*H*2 bytes depth in mm
//       LOCAL: the camera (x right, y down, z ahead) in the robot's frame, 3 x 4, row by row. X Y YAW: wheel odometry.
//       -> "add REF LOOP PROXIMITY INLIERS X Y YAW"   the robot's corrected pose; LOOP, PROXIMITY: nodes recognised, 0 = none
//   undo                            -> "undo X Y YAW"  the last picture was never added
//   refine 0|1                      whether the step between two pictures is corrected by what both show
//   poses                           -> "poses N  ID X Y YAW ..."   every picture's corrected pose
//   close                           writes the map to DB
#include <rtabmap/core/CameraModel.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/SensorData.h>
#include <rtabmap/core/Statistics.h>
#include <rtabmap/utilite/ULogger.h>

#include <iostream>
#include <opencv2/core.hpp>
#include <sstream>

using namespace rtabmap;

static void yaw_out(std::ostream &o, const Transform &t) {
  float r, p, y;
  t.getEulerAngles(r, p, y);
  o << " " << t.x() << " " << t.y() << " " << y;
}

int main() {
  ULogger::setType(ULogger::kTypeConsole);
  ULogger::setLevel(ULogger::kError);
  std::ios::sync_with_stdio(false);
  std::ostream out(std::cout.rdbuf());
  std::cout.rdbuf(std::cerr.rdbuf());  // whatever the library prints must not get between the answers
  out.precision(9);
  ParametersMap par;
  Rtabmap map;
  Transform last = Transform::getIdentity();  // where the wheels put the last picture
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "param") {
      std::string k, v;
      in >> k >> v;
      par[k] = v;
      out << "ok" << std::endl;
    } else if (cmd == "open") {
      std::string db, how;
      in >> db >> how;
      if (how == "new") std::remove(db.c_str());
      par["Mem/IncrementalMemory"] = how == "locate" ? "false" : "true";
      par["Mem/InitWMWithAllNodes"] = how == "new" ? "false" : "true";
      map.init(par, db);
      out << "ok" << std::endl;
    } else if (cmd == "add") {
      int id, w, h;
      double stamp, fx, fy, cx, cy, x, y, yaw, sxy, syaw;
      float l[12];
      in >> id >> stamp >> w >> h >> fx >> fy >> cx >> cy;
      for (float &v : l) in >> v;
      in >> x >> y >> yaw >> sxy >> syaw;
      cv::Mat bgr(h, w, CV_8UC3), depth(h, w, CV_16UC1);
      std::cin.read((char *)bgr.data, (std::streamsize)w * h * 3);
      std::cin.read((char *)depth.data, (std::streamsize)w * h * 2);
      if (!in || !std::cin) return 1;
      Transform local(l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7], l[8], l[9], l[10], l[11]);
      SensorData data(bgr, depth, CameraModel(fx, fy, cx, cy, local, 0, cv::Size(w, h)), id, stamp);
      cv::Mat cov = cv::Mat::eye(6, 6, CV_64FC1) * 1e-6;
      cov.at<double>(0, 0) = cov.at<double>(1, 1) = sxy * sxy;
      cov.at<double>(5, 5) = syaw * syaw;
      Transform odom(x, y, 0, 0, 0, yaw);
      map.process(data, odom, cov);
      last = odom;
      const Statistics &s = map.getStatistics();
      auto d = s.data();
      auto it = d.find(Statistics::kLoopVisual_inliers());
      out << "add " << s.refImageId() << " " << s.loopClosureId() << " " << s.proximityDetectionId() << " " << (it == d.end() ? 0 : (int)it->second);
      yaw_out(out, map.getMapCorrection() * odom);
      out << std::endl;
    } else if (cmd == "reject") {  // forget what the last picture was recognised as
      map.rejectLastLoopClosure();
      out << "reject";
      yaw_out(out, map.getMapCorrection() * last);
      out << std::endl;
    } else if (cmd == "undo") {
      map.deleteLastLocation();
      out << "undo";
      yaw_out(out, map.getMapCorrection() * last);
      out << std::endl;
    } else if (cmd == "refine") {
      int on;
      in >> on;
      par["RGBD/NeighborLinkRefining"] = on ? "true" : "false";
      map.parseParameters(par);
      out << "ok" << std::endl;
    } else if (cmd == "poses") {
      std::map<int, Transform> poses;
      std::multimap<int, Link> links;
      map.getGraph(poses, links, true, true);
      std::ostringstream o;
      o.precision(9);
      int n = 0;
      for (auto &p : poses)
        if (p.first > 0) {
          o << " " << p.first;
          yaw_out(o, p.second);
          n++;
        }
      out << "poses " << n << o.str() << std::endl;
    } else if (cmd == "close") {
      map.close(true);
      out << "ok" << std::endl;
      return 0;
    } else {
      out << "what: " << cmd << std::endl;
    }
  }
}
