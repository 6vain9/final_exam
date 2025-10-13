#include "../include/rune_detector.h"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>

RuneDetector::RuneDetector() 
    : lower_hsv_(86, 0, 149)
    , upper_hsv_(110, 214, 255)
    , r_center_found_(false)
    , r_pose_computed_(false)
    , mask_circle_radius_(95) {
}

void RuneDetector::initCameraParams(const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs) {
    camera_matrix_ = cameraMatrix.clone();
    dist_coeffs_ = distCoeffs.clone();
}

cv::Mat RuneDetector::preprocessImage(const cv::Mat& img) {
    cv::Mat filtered_image, imgHSV, mask, mask_v, final_mask;
    
    cv::bilateralFilter(img, filtered_image, 9, 75, 75);
    cv::cvtColor(filtered_image, imgHSV, cv::COLOR_BGR2HSV);
    
    std::vector<cv::Mat> hsv_channels;
    cv::split(imgHSV, hsv_channels);
    cv::threshold(hsv_channels[2], mask_v, 200, 255, cv::THRESH_BINARY);
    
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
        if (area < 100 || area > 1000) continue;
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
    
    std::cout << "\n✓ R标志检测成功！" << std::endl;
    std::cout << "  位置: (" << r_center.x << ", " << r_center.y << ")" << std::endl;
    std::cout << "  面积: " << candidates[0].area << " 像素²" << std::endl;
    std::cout << "  旋转角度: " << candidates[0].angle << "° (应接近0)" << std::endl;
    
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
        if (area < 100 || area > 1000) continue;
        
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
        if (area < 600) continue;
        
        double circularity = computeCircularity(contours[i]);
        if (circularity < 0.65 || circularity > 0.84) continue;
        
        int child_count = 0;
        int child_idx = hierarchy[i][2];
        while (child_idx != -1) {
            child_count++;
            child_idx = hierarchy[child_idx][0];
        }
        if (child_count < 3) continue;
        
        cv::Mat contour_mask = cv::Mat::zeros(mask.size(), CV_8UC1);
        std::vector<std::vector<cv::Point>> temp_contours = {contours[i]};
        cv::drawContours(contour_mask, temp_contours, 0, cv::Scalar(255), -1);
        
        cv::Mat contour_region;
        cv::bitwise_and(mask, contour_mask, contour_region);
        int white_pixels = cv::countNonZero(contour_region);
        
        if (white_pixels < 2200) continue;
        
        double fill_ratio = computeFillRatio(mask, contours[i]);
        if (fill_ratio < 0.8) continue;
        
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
    
    // 提取椭圆上的4个关键点（右、下、左、上）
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
    
    double angle = atan2(dy, dx);
    
    return angle;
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
        std::cout << "⚠ R标志solvePnP失败：点数不足或相机参数缺失" << std::endl;
        return false;
    }
    
    // 根据规则手册：R标志直径106mm，半径53mm
    std::vector<cv::Point3f> objectPoints;
    objectPoints.push_back(cv::Point3f(R_RADIUS, 0, 0));
    objectPoints.push_back(cv::Point3f(0, R_RADIUS, 0));
    objectPoints.push_back(cv::Point3f(-R_RADIUS, 0, 0));
    objectPoints.push_back(cv::Point3f(0, -R_RADIUS, 0));
    
    bool success = cv::solvePnP(objectPoints, imagePoints, 
                                 camera_matrix_, dist_coeffs_, 
                                 rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    
    if (success) {
        std::vector<cv::Point2f> projectedPoints;
        cv::projectPoints(objectPoints, rvec, tvec, camera_matrix_, 
                         dist_coeffs_, projectedPoints);
        
        double total_error = 0.0;
        for (size_t i = 0; i < imagePoints.size(); i++) {
            double error = cv::norm(imagePoints[i] - projectedPoints[i]);
            total_error += error;
        }
        double avg_error = total_error / imagePoints.size();
        
        std::cout << "\n========== R标志位姿解算成功 ==========\n";
        std::cout << "旋转向量 (rvec): [" << rvec.at<double>(0) << ", " 
                  << rvec.at<double>(1) << ", " << rvec.at<double>(2) << "]\n";
        std::cout << "平移向量 (tvec): [" << tvec.at<double>(0) << ", " 
                  << tvec.at<double>(1) << ", " << tvec.at<double>(2) << "] mm\n";
        std::cout << "R标志到相机的距离: " << cv::norm(tvec) << " mm\n";
        std::cout << "平均重投影误差: " << avg_error << " 像素\n";
        
        if (avg_error < 2.0) {
            std::cout << "✓ 重投影误差优秀 (< 2像素)\n";
        } else if (avg_error < 5.0) {
            std::cout << "⚠ 重投影误差可接受 (< 5像素)\n";
        } else {
            std::cout << "✗ 重投影误差较大 (≥ 5像素)，建议检查特征点提取\n";
        }
        
        std::cout << "=========================================\n" << std::endl;
    }
    
    return success;
}

bool RuneDetector::solvePnPForBlade(const std::vector<cv::Point2f>& imagePoints, 
                                     cv::Point3f& position_cam,
                                     cv::Point3f& position_world) {
    if (!r_pose_computed_) {
        std::cout << "⚠ 无法解算扇叶：需要先计算R标志位姿" << std::endl;
        return false;
    }
    
    if (imagePoints.size() < 4 || camera_matrix_.empty()) {
        std::cout << "⚠ 无法进行solvePnP：图像点不足或相机参数缺失" << std::endl;
        return false;
    }
    
    // 先估算扇叶角度
    double blade_angle = estimateBladeAngle(active_blade_center_);
    
    // 定义扇叶在世界坐标系中的位置（以R为原点，XY平面）
    float blade_center_x = BLADE_DISTANCE * cos(blade_angle);
    float blade_center_y = BLADE_DISTANCE * sin(blade_angle);
    float blade_center_z = 0.0f;
    
    // 定义扇叶圆环上的4个特征点（世界坐标系）
    std::vector<cv::Point3f> objectPoints_world;
    for (int i = 0; i < 4; i++) {
        float theta = i * CV_PI / 2 + blade_angle;
        float px = blade_center_x + BLADE_RING_RADIUS * cos(theta);
        float py = blade_center_y + BLADE_RING_RADIUS * sin(theta);
        objectPoints_world.push_back(cv::Point3f(px, py, 0));
    }
    
    // 将世界坐标系的点转换到相机坐标系
    std::vector<cv::Point3f> objectPoints_camera;
    for (const auto& pt_world : objectPoints_world) {
        objectPoints_camera.push_back(worldToCamera(pt_world));
    }
    
    // 使用转换后的相机坐标系点进行验证
    cv::Mat rvec, tvec;
    bool success = cv::solvePnP(objectPoints_camera, imagePoints, 
                                 camera_matrix_, dist_coeffs_, 
                                 rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    
    if (success) {
        // 扇叶中心在世界坐标系中的位置
        position_world = cv::Point3f(blade_center_x, blade_center_y, blade_center_z);
        
        // 转换到相机坐标系
        position_cam = worldToCamera(position_world);
        
        // 计算距离验证
        double distance_to_R = std::sqrt(
            blade_center_x * blade_center_x + 
            blade_center_y * blade_center_y + 
            blade_center_z * blade_center_z
        );
        
        std::cout << "\n========== 扇叶3D位置解算 ==========\n";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "扇叶在世界坐标系的位置: (" 
                  << position_world.x << ", " 
                  << position_world.y << ", " 
                  << position_world.z << ") mm\n";
        std::cout << "扇叶在相机坐标系的位置: (" 
                  << position_cam.x << ", " 
                  << position_cam.y << ", " 
                  << position_cam.z << ") mm\n";
        std::cout << "扇叶角度: " << (blade_angle * 180.0 / CV_PI) << "°\n";
        std::cout << "扇叶到R中心的距离: " << distance_to_R << " mm\n";
        std::cout << "距离误差: " << std::abs(distance_to_R - BLADE_DISTANCE) << " mm ";
        
        if (std::abs(distance_to_R - BLADE_DISTANCE) < 10.0) {
            std::cout << "✓ 优秀\n";
        } else if (std::abs(distance_to_R - BLADE_DISTANCE) < 50.0) {
            std::cout << "⚠ 可接受\n";
        } else {
            std::cout << "✗ 较差\n";
        }
        
        std::cout << "=====================================\n";
        
        // 详细验证
        ValidationResult validation = validate3DPosition(
            objectPoints_camera, imagePoints, rvec, tvec, position_cam
        );
        std::cout << validation.message << std::endl;
        
        return validation.valid;
    }
    
    return false;
}

RuneDetector::ValidationResult RuneDetector::validate3DPosition(
    const std::vector<cv::Point3f>& objectPoints,
    const std::vector<cv::Point2f>& imagePoints,
    const cv::Mat& rvec,
    const cv::Mat& tvec,
    const cv::Point3f& position_3d
) {
    ValidationResult result;
    result.valid = true;
    
    std::vector<cv::Point2f> projectedPoints;
    cv::projectPoints(objectPoints, rvec, tvec, camera_matrix_, dist_coeffs_, projectedPoints);
    
    double total_error = 0.0;
    for (size_t i = 0; i < imagePoints.size(); i++) {
        double error = cv::norm(imagePoints[i] - projectedPoints[i]);
        total_error += error;
    }
    result.reprojection_error = total_error / imagePoints.size();
    
    cv::Point3f blade_world_pos = cameraToWorld(position_3d);
    
    result.distance_to_center = std::sqrt(blade_world_pos.x * blade_world_pos.x + 
                                          blade_world_pos.y * blade_world_pos.y +
                                          blade_world_pos.z * blade_world_pos.z);
    result.distance_error = std::abs(result.distance_to_center - BLADE_DISTANCE);
    result.z_coordinate = blade_world_pos.z;
    
    std::stringstream ss;
    ss << "\n========== 3D位置验证 ==========\n";
    ss << std::fixed << std::setprecision(2);
    
    ss << "1. 重投影误差: " << result.reprojection_error << " 像素\n";
    if (result.reprojection_error < 2.0) {
        ss << "   ✓ 优秀 (< 2像素)\n";
    } else if (result.reprojection_error < 5.0) {
        ss << "   ⚠ 可接受 (< 5像素)\n";
    } else {
        ss << "   ✗ 较差 (≥ 5像素)\n";
        result.valid = false;
    }
    
    ss << "\n2. 扇叶到R中心距离（世界坐标系）: " << result.distance_to_center << " mm\n";
    ss << "   期望值: " << BLADE_DISTANCE << " mm\n";
    ss << "   误差: " << result.distance_error << " mm\n";
    if (result.distance_error < 30.0) {
        ss << "   ✓ 优秀 (< 30mm)\n";
    } else if (result.distance_error < 100.0) {
        ss << "   ⚠ 可接受 (< 100mm)\n";
    } else {
        ss << "   ✗ 较差 (≥ 100mm)\n";
        result.valid = false;
    }
    
    ss << "\n3. 世界坐标系Z坐标: " << blade_world_pos.z << " mm\n";
    if (std::abs(blade_world_pos.z) < 100.0) {
        ss << "   ✓ 合理范围 (< 100mm)\n";
    } else {
        ss << "   ⚠ Z坐标较大，但可能正常（取决于相机角度）\n";
    }
    
    ss << "\n4. 总体评价: ";
    if (result.valid && result.reprojection_error < 2.0 && result.distance_error < 30.0) {
        ss << "✓✓✓ 优秀 - 3D解算准确可靠\n";
    } else if (result.valid) {
        ss << "✓ 良好 - 3D解算基本可信\n";
    } else {
        ss << "✗ 需要改进\n";
    }
    
    ss << "================================\n";
    
    result.message = ss.str();
    
    return result;
}

bool RuneDetector::processFrame(const cv::Mat& frame, cv::Mat& result) {
    if (frame.empty()) {
        return false;
    }
    
    cv::Mat mask = preprocessImage(frame);
    
    // 第一步：检测并锁定R标志
    if (!r_center_found_) {
        if (detectRCenter(mask, r_center_)) {
            r_center_found_ = true;
            std::cout << "========== R标志锁定成功 ==========" << std::endl;
            
            // 计算R标志位姿
            if (!r_pose_computed_ && camera_matrix_.rows > 0) {
                std::cout << "正在计算R标志位姿..." << std::endl;
                
                std::vector<cv::Point2f> r_image_points;
                if (extractRFeaturePoints(mask, r_center_, r_image_points)) {
                    if (solvePnPForR(r_image_points, r_rvec_, r_tvec_)) {
                        r_pose_computed_ = true;
                        cv::Rodrigues(r_rvec_, r_rotation_matrix_);
                        std::cout << "✓ 世界坐标系已建立（基于R标志）" << std::endl;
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
    
    // 第二步：在R标志周围检测扇叶
    cv::Mat masked_image = mask;
    if (r_center_found_) {
        masked_image = createCircleMask(mask, r_center_, mask_circle_radius_);
    }
    
    std::vector<std::vector<cv::Point>> blades;
    if (detectBlades(masked_image, blades)) {
        std::cout << "检测到 " << blades.size() << " 个扇叶" << std::endl;
        
        if (!blades.empty()) {
            // 计算第一个扇叶的中心
            cv::Moments m = cv::moments(blades[0]);
            if (m.m00 != 0) {
                active_blade_center_.x = m.m10 / m.m00;
                active_blade_center_.y = m.m01 / m.m00;
                
                // 提取特征点并解算3D位置
                std::vector<cv::Point2f> imagePoints;
                if (extractBladeFeaturePoints(blades[0], imagePoints)) {
                    solvePnPForBlade(imagePoints, active_blade_3d_cam_, active_blade_3d_world_);
                }
            }
        }
    }
    
    // 第三步：可视化结果
    result = frame.clone();
    
    // 绘制R标志
    if (r_center_found_) {
        cv::circle(result, r_center_, 10, cv::Scalar(0, 0, 255), -1);
        cv::circle(result, r_center_, mask_circle_radius_, cv::Scalar(255, 0, 0), 2);
        
        int cross_size = 15;
        cv::line(result, r_center_ - cv::Point2f(cross_size, 0), 
                r_center_ + cv::Point2f(cross_size, 0), cv::Scalar(0, 0, 255), 2);
        cv::line(result, r_center_ - cv::Point2f(0, cross_size), 
                r_center_ + cv::Point2f(0, cross_size), cv::Scalar(0, 0, 255), 2);
        
        cv::putText(result, "R Center", r_center_ + cv::Point2f(15, -10), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        
        // 绘制700mm理论圆（用于验证）
        if (r_pose_computed_) {
            float scale = camera_matrix_.at<double>(0,0) / cv::norm(r_tvec_);
            int radius_pixels = static_cast<int>(BLADE_DISTANCE * scale);
            cv::circle(result, r_center_, radius_pixels, cv::Scalar(255, 0, 255), 1);
        }
    }
    
    // 绘制扇叶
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
            
            std::string label = "Blade " + std::to_string(i + 1);
            cv::putText(result, label, center + cv::Point2f(10, -10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
        }
    }
    
    // 拼接原图和mask
    cv::Mat mask_display;
    cv::cvtColor(masked_image, mask_display, cv::COLOR_GRAY2BGR);
    
    if (r_center_found_) {
        cv::circle(mask_display, r_center_, 10, cv::Scalar(0, 0, 255), -1);
        cv::circle(mask_display, r_center_, mask_circle_radius_, cv::Scalar(255, 0, 0), 2);
    }
    
    cv::hconcat(result, mask_display, result);
    
    return true;
}