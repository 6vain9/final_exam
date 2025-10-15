#include "../include/rune_detector.h"
#include <iostream>
#include <cmath>

RuneDetector::RuneDetector() 
    : R_RADIUS(53.0f)
    , BLADE_RING_RADIUS(152.0f)
    , BLADE_DISTANCE(700.0f)
    , lower_hsv_(86, 0, 149)
    , upper_hsv_(110, 214, 255)
    , bilateral_d_(9)
    , bilateral_sigma_color_(75)
    , bilateral_sigma_space_(75)
    , v_threshold_(200)
    , r_marker_min_area_(50)
    , r_marker_max_area_(800)
    , blade_min_area_(600)
    , blade_min_circularity_(0.65)
    , blade_max_circularity_(0.84)
    , blade_min_child_contours_(3)
    , blade_min_white_pixels_(2200)
    , blade_min_fill_ratio_(0.8)
    , mask_circle_radius_(95)
    , r_pose_computed_(false)
    , r_center_found_(false)
    , blade_angle_(0.0) {
}

void RuneDetector::setConfig(const HSVThreshold& hsv,
                             const PreprocessingConfig& preproc,
                             const DetectionConfig& detect,
                             const RuneParams& rune) {
    lower_hsv_ = hsv.lower;
    upper_hsv_ = hsv.upper;
    
    bilateral_d_ = preproc.bilateral_d;
    bilateral_sigma_color_ = preproc.bilateral_sigma_color;
    bilateral_sigma_space_ = preproc.bilateral_sigma_space;
    v_threshold_ = preproc.v_threshold;
    
    r_marker_min_area_ = detect.r_marker_min_area;
    r_marker_max_area_ = detect.r_marker_max_area;
    blade_min_area_ = detect.blade_min_area;
    blade_min_circularity_ = detect.blade_min_circularity;
    blade_max_circularity_ = detect.blade_max_circularity;
    blade_min_child_contours_ = detect.blade_min_child_contours;
    blade_min_white_pixels_ = detect.blade_min_white_pixels;
    blade_min_fill_ratio_ = detect.blade_min_fill_ratio;
    mask_circle_radius_ = detect.mask_circle_radius;
    
    R_RADIUS = rune.r_radius;
    BLADE_RING_RADIUS = rune.blade_ring_radius;
    BLADE_DISTANCE = rune.blade_distance_to_center;
}

void RuneDetector::initCameraParams(const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs) {
    camera_matrix_ = cameraMatrix.clone();
    dist_coeffs_ = distCoeffs.clone();
}

cv::Mat RuneDetector::preprocessImage(const cv::Mat& img) {
    cv::Mat filtered_image, imgHSV, mask, mask_v, final_mask;
    
    cv::bilateralFilter(img, filtered_image, bilateral_d_, 
                       bilateral_sigma_color_, bilateral_sigma_space_);
    cv::cvtColor(filtered_image, imgHSV, cv::COLOR_BGR2HSV);
    
    std::vector<cv::Mat> hsv_channels;
    cv::split(imgHSV, hsv_channels);
    cv::threshold(hsv_channels[2], mask_v, v_threshold_, 255, cv::THRESH_BINARY);
    
    cv::inRange(imgHSV, lower_hsv_, upper_hsv_, mask);
    cv::bitwise_and(mask_v, mask, final_mask);
    
    return final_mask;
}

bool RuneDetector::detectRCenter(const cv::Mat& mask, cv::Point2f& r_center) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    
    cv::findContours(mask.clone(), contours, hierarchy, 
                     cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    
    cv::Point2f image_center(mask.cols / 2.0f, mask.rows / 2.0f);
    
    struct RCandidate {
        cv::Point2f center;
        double area;
        double angle;
        double distance_to_center;
        int index;
    };
    std::vector<RCandidate> candidates;
    
    for (size_t i = 0; i < contours.size(); i++) {
        if (contours[i].size() < 5) continue;
        
        double area = cv::contourArea(contours[i]);
        if (area < r_marker_min_area_ || area > r_marker_max_area_) continue;
        if (hierarchy[i][2] != -1) continue;
        
        cv::RotatedRect min_rect = cv::minAreaRect(contours[i]);
        float angle = min_rect.angle;
        
        double rotation_angle = std::abs(angle);
        if (rotation_angle > 45) {
            rotation_angle = 90 - rotation_angle;
        }
        
        if (rotation_angle > 15.0) continue;
        
        cv::Point2f center = min_rect.center;
        double distance = cv::norm(center - image_center);
        
        double max_distance = std::min(mask.cols, mask.rows) * 0.4;
        if (distance > max_distance) continue;
        
        RCandidate candidate;
        candidate.center = center;
        candidate.area = area;
        candidate.angle = rotation_angle;
        candidate.distance_to_center = distance;
        candidate.index = i;
        candidates.push_back(candidate);
    }
    
    if (candidates.empty()) {
        return false;
    }
    
    std::sort(candidates.begin(), candidates.end(), 
              [](const RCandidate& a, const RCandidate& b) {
                  if (std::abs(a.angle - b.angle) > 2.0) {
                      return a.angle < b.angle;
                  }
                  return a.distance_to_center < b.distance_to_center;
              });
    
    r_center = candidates[0].center;
    std::cout << "R marker detected at (" << r_center.x << ", " << r_center.y << ")" << std::endl;
    
    return true;
}

cv::Mat RuneDetector::createCircleMask(const cv::Mat& mask, const cv::Point2f& center, int radius) {
    cv::Mat masked = mask.clone();
    cv::circle(masked, center, radius, cv::Scalar(0), -1);
    return masked;
}

bool RuneDetector::extractRFeaturePoints(const cv::Mat& mask, const cv::Point2f& r_center,
                                          std::vector<cv::Point2f>& feature_points) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    
    cv::findContours(mask.clone(), contours, hierarchy, 
                     cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    
    double min_dist = 1e9;
    int r_contour_idx = -1;
    
    for (size_t i = 0; i < contours.size(); i++) {
        if (hierarchy[i][2] != -1) continue;
        
        double area = cv::contourArea(contours[i]);
        if (area < r_marker_min_area_ || area > r_marker_max_area_) continue;
        
        cv::Moments m = cv::moments(contours[i]);
        if (m.m00 == 0) continue;
        
        cv::Point2f center(m.m10/m.m00, m.m01/m.m00);
        double dist = cv::norm(center - r_center);
        
        if (dist < min_dist && dist < 50) {
            min_dist = dist;
            r_contour_idx = i;
        }
    }
    
    if (r_contour_idx == -1 || contours[r_contour_idx].size() < 5) {
        return false;
    }
    
    cv::RotatedRect ellipse = cv::fitEllipse(contours[r_contour_idx]);
    
    float a = ellipse.size.width / 2.0f;
    float b = ellipse.size.height / 2.0f;
    float angle = ellipse.angle * CV_PI / 180.0f;
    
    feature_points.clear();
    feature_points.push_back(ellipse.center + cv::Point2f(a * cos(angle), a * sin(angle)));
    feature_points.push_back(ellipse.center + cv::Point2f(-b * sin(angle), b * cos(angle)));
    feature_points.push_back(ellipse.center + cv::Point2f(-a * cos(angle), -a * sin(angle)));
    feature_points.push_back(ellipse.center + cv::Point2f(b * sin(angle), -b * cos(angle)));
    
    return true;
}

double RuneDetector::computeCircularity(const std::vector<cv::Point>& contour) {
    double area = cv::contourArea(contour);
    double perimeter = cv::arcLength(contour, true);
    
    if (perimeter == 0) return 0;
    return (4 * CV_PI * area) / (perimeter * perimeter);
}

double RuneDetector::computeFillRatio(const cv::Mat& mask, const std::vector<cv::Point>& contour) {
    cv::Mat contour_mask = cv::Mat::zeros(mask.size(), CV_8UC1);
    std::vector<std::vector<cv::Point>> contours = {contour};
    cv::drawContours(contour_mask, contours, 0, cv::Scalar(255), -1);
    
    cv::Mat contour_region;
    cv::bitwise_and(mask, contour_mask, contour_region);
    int white_pixels = cv::countNonZero(contour_region);
    
    double contour_area = cv::contourArea(contour);
    
    if (contour_area == 0) return 0;
    
    return white_pixels / contour_area;
}

bool RuneDetector::detectBlades(const cv::Mat& mask, std::vector<std::vector<cv::Point>>& blades) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    
    cv::findContours(mask.clone(), contours, hierarchy, 
                     cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    
    blades.clear();
    
    for (size_t i = 0; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        if (area < blade_min_area_) continue;
        
        double circularity = computeCircularity(contours[i]);
        if (circularity < blade_min_circularity_ || circularity > blade_max_circularity_) continue;
        
        int child_count = 0;
        int child_idx = hierarchy[i][2];
        while (child_idx != -1) {
            child_count++;
            child_idx = hierarchy[child_idx][0];
        }
        if (child_count < blade_min_child_contours_) continue;
        
        cv::Mat contour_mask = cv::Mat::zeros(mask.size(), CV_8UC1);
        std::vector<std::vector<cv::Point>> temp_contours = {contours[i]};
        cv::drawContours(contour_mask, temp_contours, 0, cv::Scalar(255), -1);
        
        cv::Mat contour_region;
        cv::bitwise_and(mask, contour_mask, contour_region);
        int white_pixels = cv::countNonZero(contour_region);
        
        if (white_pixels < blade_min_white_pixels_) continue;
        
        double fill_ratio = computeFillRatio(mask, contours[i]);
        if (fill_ratio < blade_min_fill_ratio_) continue;
        
        blades.push_back(contours[i]);
    }
    
    return !blades.empty();
}

bool RuneDetector::extractBladeFeaturePoints(const std::vector<cv::Point>& contour,
                                              std::vector<cv::Point2f>& feature_points) {
    if (contour.size() < 5) return false;
    
    cv::RotatedRect ellipse = cv::fitEllipse(contour);
    
    feature_points.clear();
    float a = ellipse.size.width / 2.0f;
    float b = ellipse.size.height / 2.0f;
    float angle = ellipse.angle * CV_PI / 180.0f;
    
    for (int i = 0; i < 4; i++) {
        float theta = i * CV_PI / 2;
        cv::Point2f pt;
        pt.x = ellipse.center.x + a * cos(theta) * cos(angle) - b * sin(theta) * sin(angle);
        pt.y = ellipse.center.y + a * cos(theta) * sin(angle) + b * sin(theta) * cos(angle);
        feature_points.push_back(pt);
    }
    
    return true;
}

double RuneDetector::estimateBladeAngle(const cv::Point2f& blade_center) {
    if (!r_center_found_) {
        return 0.0;
    }
    
    float dx = blade_center.x - r_center_.x;
    float dy = blade_center.y - r_center_.y;
    
    return atan2(dy, dx);
}

cv::Point3f RuneDetector::cameraToWorld(const cv::Point3f& point_cam) {
    if (!r_pose_computed_) {
        return cv::Point3f(0, 0, 0);
    }
    
    cv::Mat pt_cam = (cv::Mat_<double>(3, 1) << point_cam.x, point_cam.y, point_cam.z);
    cv::Mat pt_world = r_rotation_matrix_.t() * (pt_cam - r_tvec_);
    
    return cv::Point3f(pt_world.at<double>(0), pt_world.at<double>(1), pt_world.at<double>(2));
}

cv::Point3f RuneDetector::worldToCamera(const cv::Point3f& point_world) {
    if (!r_pose_computed_) {
        return cv::Point3f(0, 0, 0);
    }
    
    cv::Mat pt_world = (cv::Mat_<double>(3, 1) << point_world.x, point_world.y, point_world.z);
    cv::Mat pt_cam = r_rotation_matrix_ * pt_world + r_tvec_;
    
    return cv::Point3f(pt_cam.at<double>(0), pt_cam.at<double>(1), pt_cam.at<double>(2));
}

bool RuneDetector::solvePnPForR(const std::vector<cv::Point2f>& imagePoints, 
                                 cv::Mat& rvec, cv::Mat& tvec) {
    if (imagePoints.size() < 4 || camera_matrix_.empty()) {
        return false;
    }
    
    std::vector<cv::Point3f> objectPoints;
    objectPoints.push_back(cv::Point3f(R_RADIUS, 0, 0));
    objectPoints.push_back(cv::Point3f(0, R_RADIUS, 0));
    objectPoints.push_back(cv::Point3f(-R_RADIUS, 0, 0));
    objectPoints.push_back(cv::Point3f(0, -R_RADIUS, 0));
    
    bool success = cv::solvePnP(objectPoints, imagePoints, 
                                 camera_matrix_, dist_coeffs_, 
                                 rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    
    if (success) {
        std::cout << "R marker pose computed. Distance: " << cv::norm(tvec) << " mm" << std::endl;
    }
    
    return success;
}

bool RuneDetector::solvePnPForBlade(const std::vector<cv::Point2f>& imagePoints, 
                                     cv::Point3f& position_cam,
                                     cv::Point3f& position_world) {
    if (!r_pose_computed_ || imagePoints.size() < 4 || camera_matrix_.empty()) {
        return false;
    }
    
    // ä¼°ç®—æ‰‡å¶è§’åº¦
    double blade_angle = estimateBladeAngle(active_blade_center_);
    blade_angle_ = blade_angle;
    
    // å®šä¹‰æ‰‡å¶åœ¨ä¸–ç•Œåæ ‡ç³»ä¸­çš„ä½ç½®
    float blade_center_x = BLADE_DISTANCE * cos(blade_angle);
    float blade_center_y = BLADE_DISTANCE * sin(blade_angle);
    float blade_center_z = 0.0f;
    
    // å®šä¹‰æ‰‡å¶åœ†çŽ¯ä¸Šçš„4ä¸ªç‰¹å¾ç‚¹ï¼ˆä¸–ç•Œåæ ‡ç³»ï¼‰
    std::vector<cv::Point3f> objectPoints_world;
    for (int i = 0; i < 4; i++) {
        float theta = i * CV_PI / 2 + blade_angle;
        float px = blade_center_x + BLADE_RING_RADIUS * cos(theta);
        float py = blade_center_y + BLADE_RING_RADIUS * sin(theta);
        objectPoints_world.push_back(cv::Point3f(px, py, 0));
    }
    
    // è½¬æ¢åˆ°ç›¸æœºåæ ‡ç³»
    std::vector<cv::Point3f> objectPoints_camera;
    for (const auto& pt_world : objectPoints_world) {
        objectPoints_camera.push_back(worldToCamera(pt_world));
    }
    
    // éªŒè¯
    cv::Mat rvec, tvec;
    bool success = cv::solvePnP(objectPoints_camera, imagePoints, 
                                 camera_matrix_, dist_coeffs_, 
                                 rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    
    if (success) {
        position_world = cv::Point3f(blade_center_x, blade_center_y, blade_center_z);
        position_cam = worldToCamera(position_world);
        return true;
    }
    
    return false;
}

bool RuneDetector::processFrame(const cv::Mat& frame, cv::Mat& result) {
    if (frame.empty()) {
        return false;
    }
    
    cv::Mat mask = preprocessImage(frame);
    
    // æ£€æµ‹å¹¶é”å®šRæ ‡å¿—
    if (!r_center_found_) {
        if (detectRCenter(mask, r_center_)) {
            r_center_found_ = true;
            
            // è®¡ç®—Ræ ‡å¿—ä½å§¿
            if (!r_pose_computed_ && camera_matrix_.rows > 0) {
                std::vector<cv::Point2f> r_image_points;
                if (extractRFeaturePoints(mask, r_center_, r_image_points)) {
                    if (solvePnPForR(r_image_points, r_rvec_, r_tvec_)) {
                        r_pose_computed_ = true;
                        cv::Rodrigues(r_rvec_, r_rotation_matrix_);
                        std::cout << "World coordinate system established" << std::endl;
                    }
                }
            }
        } else {
            result = frame.clone();
            cv::putText(result, "Searching for R marker...", cv::Point(10, 30),
                       cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);
            return true;
        }
    }
    
    // æ£€æµ‹æ‰‡å¶
    cv::Mat masked_image = mask;
    if (r_center_found_) {
        masked_image = createCircleMask(mask, r_center_, mask_circle_radius_);
    }
    
    std::vector<std::vector<cv::Point>> blades;
    if (detectBlades(masked_image, blades) && !blades.empty()) {
        // è®¡ç®—ç¬¬ä¸€ä¸ªæ‰‡å¶çš„ä¸­å¿ƒ
        cv::Moments m = cv::moments(blades[0]);
        if (m.m00 != 0) {
            active_blade_center_.x = m.m10 / m.m00;
            active_blade_center_.y = m.m01 / m.m00;
            
            // æå–ç‰¹å¾ç‚¹å¹¶è§£ç®—3Dä½ç½®
            std::vector<cv::Point2f> imagePoints;
            if (extractBladeFeaturePoints(blades[0], imagePoints)) {
                solvePnPForBlade(imagePoints, active_blade_3d_cam_, active_blade_3d_world_);
            }
        }
    }
    
    // å¯è§†åŒ–ç»“æžœ
    result = frame.clone();
    
    // ç»˜åˆ¶Ræ ‡å¿—
    if (r_center_found_) {
        cv::circle(result, r_center_, 10, cv::Scalar(0, 0, 255), -1);
        
        int cross_size = 15;
        cv::line(result, r_center_ - cv::Point2f(cross_size, 0), 
                r_center_ + cv::Point2f(cross_size, 0), cv::Scalar(0, 0, 255), 2);
        cv::line(result, r_center_ - cv::Point2f(0, cross_size), 
                r_center_ + cv::Point2f(0, cross_size), cv::Scalar(0, 0, 255), 2);
        
        cv::putText(result, "R Center", r_center_ + cv::Point2f(15, -10), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    }
    
    // ç»˜åˆ¶æ‰‡å¶
    for (size_t i = 0; i < blades.size(); i++) {
        std::vector<std::vector<cv::Point>> temp = {blades[i]};
        cv::Scalar color = (i == 0) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 255, 255);
        cv::drawContours(result, temp, 0, color, 2);
        
        cv::Moments m = cv::moments(blades[i]);
        if (m.m00 != 0) {
            cv::Point2f center(m.m10 / m.m00, m.m01 / m.m00);
            cv::circle(result, center, 5, color, -1);
            
            if (r_center_found_) {
                cv::line(result, r_center_, center, cv::Scalar(255, 255, 0), 1);
            }
        }
    }
    
    // æ‹¼æŽ¥åŽŸå›¾å’Œmask
    cv::Mat mask_display;
    cv::cvtColor(masked_image, mask_display, cv::COLOR_GRAY2BGR);
    
    if (r_center_found_) {
        cv::circle(mask_display, r_center_, 10, cv::Scalar(0, 0, 255), -1);
    }
    
    cv::hconcat(result, mask_display, result);
    
    return true;
}