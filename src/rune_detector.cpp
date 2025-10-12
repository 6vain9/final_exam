#include "../include/rune_detector.h"
#include <iostream>

RuneDetector::RuneDetector() 
    : lower_hsv_(86, 0, 149)
    , upper_hsv_(110, 214, 255)
    , r_center_found_(false)
    , mask_circle_radius_(95) {
}

void RuneDetector::initCameraParams(const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs) {
    camera_matrix_ = cameraMatrix.clone();
    dist_coeffs_ = distCoeffs.clone();
}

cv::Mat RuneDetector::preprocessImage(const cv::Mat& img) {
    cv::Mat filtered_image, imgHSV, mask, mask_v, final_mask;
    
    // 双边滤波去噪
    cv::bilateralFilter(img, filtered_image, 9, 75, 75);
    
    // 转换到HSV色彩空间
    cv::cvtColor(filtered_image, imgHSV, cv::COLOR_BGR2HSV);
    
    // 提取V通道并二值化
    std::vector<cv::Mat> hsv_channels;
    cv::split(imgHSV, hsv_channels);
    cv::threshold(hsv_channels[2], mask_v, 200, 255, cv::THRESH_BINARY);
    
    // HSV颜色范围分割
    cv::inRange(imgHSV, lower_hsv_, upper_hsv_, mask);
    
    // 结合V通道和颜色分割结果
    cv::bitwise_and(mask_v, mask, final_mask);
    
    return final_mask;
}

bool RuneDetector::detectRCenter(const cv::Mat& mask, cv::Point2f& r_center) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    
    cv::findContours(mask.clone(), contours, hierarchy, 
                     cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    
    // 图像中心点（R标志应该在图像中心附近）
    cv::Point2f image_center(mask.cols / 2.0f, mask.rows / 2.0f);
    
    // 候选R标志列表
    struct RCandidate {
        cv::Point2f center;
        double area;
        double angle;           // minAreaRect的角度
        double distance_to_center;
        int index;
    };
    std::vector<RCandidate> candidates;
    
    // 查找R标志：关键特征是不旋转！
    for (size_t i = 0; i < contours.size(); i++) {
        // 需要至少5个点才能拟合minAreaRect
        if (contours[i].size() < 5) continue;
        
        double area = cv::contourArea(contours[i]);
        
        // R标志特征1：面积范围（根据实际调整）
        if (area < 100 || area > 1000) continue;
        
        // R标志特征2：无子轮廓（实心的R标志）
        if (hierarchy[i][2] != -1) continue;
        
        // R标志特征3：使用minAreaRect检测旋转角度（核心特征！）
        cv::RotatedRect min_rect = cv::minAreaRect(contours[i]);
        float angle = min_rect.angle;
        
        // OpenCV的minAreaRect角度范围是[-90, 0)
        // 对于不旋转的矩形，角度应该接近0或-90
        // 我们需要找到最小的偏转角度
        double rotation_angle = std::abs(angle);
        if (rotation_angle > 45) {
            rotation_angle = 90 - rotation_angle;  // 转换到[0, 45]范围
        }
        
        // R标志不旋转，角度应该很小（允许±15度的偏差）
        if (rotation_angle > 15.0) {
            std::cout << "  跳过轮廓（旋转角度过大）: " << rotation_angle << "°" << std::endl;
            continue;
        }
        
        // 获取中心点
        cv::Point2f center = min_rect.center;
        
        // 计算到图像中心的距离
        double distance = cv::norm(center - image_center);
        
        // R标志特征4：应该在图像中心区域
        double max_distance = std::min(mask.cols, mask.rows) * 0.4;
        if (distance > max_distance) continue;
        
        // 添加到候选列表
        RCandidate candidate;
        candidate.center = center;
        candidate.area = area;
        candidate.angle = rotation_angle;
        candidate.distance_to_center = distance;
        candidate.index = i;
        candidates.push_back(candidate);
        
        std::cout << "  找到R候选 - 位置:(" << center.x << "," << center.y 
                  << ") 面积:" << area 
                  << " 旋转角:" << rotation_angle << "°" 
                  << " 距中心:" << distance << std::endl;
    }
    
    // 如果没有候选，返回false
    if (candidates.empty()) {
        std::cout << "未找到R标志候选（没有符合条件的轮廓）" << std::endl;
        return false;
    }
    
    // 选择最佳候选：优先选择旋转角度最小的，其次是距离中心最近的
    std::sort(candidates.begin(), candidates.end(), 
              [](const RCandidate& a, const RCandidate& b) {
                  // 首先按旋转角度排序（角度越小越好）
                  if (std::abs(a.angle - b.angle) > 2.0) {  // 角度差超过2度
                      return a.angle < b.angle;
                  }
                  // 角度相近时，按距离中心排序
                  return a.distance_to_center < b.distance_to_center;
              });
    
    // 选择第一个候选
    r_center = candidates[0].center;
    
    std::cout << "\n✓ R标志检测成功！" << std::endl;
    std::cout << "  位置: (" << r_center.x << ", " << r_center.y << ")" << std::endl;
    std::cout << "  面积: " << candidates[0].area << " 像素²" << std::endl;
    std::cout << "  旋转角度: " << candidates[0].angle << "° (应接近0)" << std::endl;
    std::cout << "  距图像中心: " << candidates[0].distance_to_center << " 像素" << std::endl;
    
    // 如果有多个候选，输出信息
    if (candidates.size() > 1) {
        std::cout << "  提示：检测到 " << candidates.size() 
                  << " 个R标志候选，已选择旋转角度最小的" << std::endl;
    }
    
    return true;
}

cv::Mat RuneDetector::createCircleMask(const cv::Mat& mask, const cv::Point2f& center, int radius) {
    cv::Mat masked = mask.clone();
    
    // 在R中心绘制黑色圆形，遮盖连接杆
    cv::circle(masked, center, radius, cv::Scalar(0), -1);
    
    return masked;
}

double RuneDetector::computeCircularity(const std::vector<cv::Point>& contour) {
    double area = cv::contourArea(contour);
    double perimeter = cv::arcLength(contour, true);
    
    if (perimeter == 0) return 0;
    
    // 圆度 = 4π * 面积 / 周长²
    return (4 * CV_PI * area) / (perimeter * perimeter);
}

double RuneDetector::computeFillRatio(const cv::Mat& mask, const std::vector<cv::Point>& contour) {
    // 创建轮廓的边界矩形
    cv::Rect bbox = cv::boundingRect(contour);
    
    // 创建轮廓掩码
    cv::Mat contour_mask = cv::Mat::zeros(mask.size(), CV_8UC1);
    std::vector<std::vector<cv::Point>> contours = {contour};
    cv::drawContours(contour_mask, contours, 0, cv::Scalar(255), -1);
    
    // 计算轮廓内的白色像素数
    cv::Mat contour_region;
    cv::bitwise_and(mask, contour_mask, contour_region);
    int white_pixels = cv::countNonZero(contour_region);
    
    // 计算轮廓面积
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
        // 计算轮廓面积
        double area = cv::contourArea(contours[i]);
        if (area < 600) continue;
        
        // 计算圆度
        double circularity = computeCircularity(contours[i]);
        if (circularity < 0.65 || circularity > 0.84) continue;
        
        // 计算子轮廓数量
        int child_count = 0;
        int child_idx = hierarchy[i][2];
        while (child_idx != -1) {
            child_count++;
            child_idx = hierarchy[child_idx][0];
        }
        if (child_count < 3) continue;
        
        // 创建轮廓掩码计算白色像素数
        cv::Mat contour_mask = cv::Mat::zeros(mask.size(), CV_8UC1);
        std::vector<std::vector<cv::Point>> temp_contours = {contours[i]};
        cv::drawContours(contour_mask, temp_contours, 0, cv::Scalar(255), -1);
        
        cv::Mat contour_region;
        cv::bitwise_and(mask, contour_mask, contour_region);
        int white_pixels = cv::countNonZero(contour_region);
        
        if (white_pixels < 2200) continue;
        
        // 计算填充度
        double fill_ratio = computeFillRatio(mask, contours[i]);
        if (fill_ratio < 0.8) continue;
        
        // 满足所有条件，加入扇叶列表
        blades.push_back(contours[i]);
        
        std::cout << "检测到扇叶 - 面积: " << area 
                  << ", 圆度: " << circularity 
                  << ", 子轮廓数: " << child_count 
                  << ", 白色像素: " << white_pixels 
                  << ", 填充度: " << fill_ratio << std::endl;
    }
    
    return !blades.empty();
}

double RuneDetector::estimateBladeAngle(const cv::Point2f& blade_center) {
    // 根据扇叶相对于R标志的位置估算其角度
    if (!r_center_found_) {
        return 0.0;
    }
    
    float dx = blade_center.x - r_center_.x;
    float dy = blade_center.y - r_center_.y;
    
    // 计算角度（弧度）
    double angle = atan2(dy, dx);
    
    return angle;
}

bool RuneDetector::solvePnPForR(const std::vector<cv::Point2f>& imagePoints, cv::Mat& rvec, cv::Mat& tvec) {
    // R标志的3D世界坐标（直径106mm，半径53mm）
    // 假设R标志在世界坐标系原点，Z=0平面上
    std::vector<cv::Point3f> objectPoints;
    
    float r_radius = 53.0f;  // R标志半径 106/2 = 53mm
    
    // R标志圆上的4个点（上下左右）
    objectPoints.push_back(cv::Point3f(r_radius, 0, 0));      // 右
    objectPoints.push_back(cv::Point3f(0, r_radius, 0));      // 下
    objectPoints.push_back(cv::Point3f(-r_radius, 0, 0));     // 左
    objectPoints.push_back(cv::Point3f(0, -r_radius, 0));     // 上
    
    if (imagePoints.size() < 4 || camera_matrix_.empty()) {
        return false;
    }
    
    bool success = cv::solvePnP(objectPoints, imagePoints, 
                                 camera_matrix_, dist_coeffs_, 
                                 rvec, tvec);
    
    return success;
}

bool RuneDetector::solvePnPForBlade(const std::vector<cv::Point2f>& imagePoints, cv::Point3f& position) {
    // 根据规则手册的实际尺寸定义3D点
    // 扇叶中心到旋转轴距离：700mm
    // 扇叶圆环直径：300mm（有效检测区），半径150mm
    // 5个扇叶均匀分布，间隔72度
    
    std::vector<cv::Point3f> objectPoints;
    
    // 方案1：如果我们知道扇叶的角度位置
    // 先估算扇叶的角度
    double blade_angle = 0.0;
    if (!imagePoints.empty() && r_center_found_) {
        // 使用第一个图像点估算角度
        blade_angle = estimateBladeAngle(imagePoints[0]);
    }
    
    float blade_distance = 700.0f;  // 扇叶中心到旋转轴的距离
    float ring_radius = 150.0f;     // 圆环半径 300/2 = 150mm
    
    // 计算扇叶中心在世界坐标系中的位置
    float blade_center_x = blade_distance * cos(blade_angle);
    float blade_center_y = blade_distance * sin(blade_angle);
    
    // 扇叶圆环上的4个特征点（相对于扇叶中心）
    // 假设圆环在扇叶中心周围均匀分布
    for (int i = 0; i < 4; i++) {
        float theta = i * CV_PI / 2 + blade_angle;  // 每90度一个点，与扇叶方向对齐
        float px = blade_center_x + ring_radius * cos(theta);
        float py = blade_center_y + ring_radius * sin(theta);
        objectPoints.push_back(cv::Point3f(px, py, 0));
    }
    
    // 方案2：使用更精确的特征点匹配
    // 如果imagePoints数量不足4个，使用简化方案
    if (imagePoints.size() < 4) {
        // 使用扇叶圆环的外接矩形的4个角点
        float half_size = ring_radius * 1.414f;  // 正方形对角线的一半
        objectPoints.clear();
        objectPoints.push_back(cv::Point3f(blade_center_x - half_size, blade_center_y - half_size, 0));
        objectPoints.push_back(cv::Point3f(blade_center_x + half_size, blade_center_y - half_size, 0));
        objectPoints.push_back(cv::Point3f(blade_center_x + half_size, blade_center_y + half_size, 0));
        objectPoints.push_back(cv::Point3f(blade_center_x - half_size, blade_center_y + half_size, 0));
    }
    
    if (imagePoints.size() < 4 || camera_matrix_.empty()) {
        return false;
    }
    
    cv::Mat rvec, tvec;
    bool success = cv::solvePnP(objectPoints, imagePoints, 
                                 camera_matrix_, dist_coeffs_, 
                                 rvec, tvec);
    
    if (success) {
        // tvec是相机坐标系下的位置
        position.x = tvec.at<double>(0);
        position.y = tvec.at<double>(1);
        position.z = tvec.at<double>(2);
        
        std::cout << "扇叶3D位置（相机坐标系）: (" 
                  << position.x << ", " 
                  << position.y << ", " 
                  << position.z << ") mm" << std::endl;
        
        // 输出扇叶在世界坐标系中的估算位置
        std::cout << "扇叶在世界坐标系的估算位置: (" 
                  << blade_center_x << ", " 
                  << blade_center_y << ", 0) mm" << std::endl;
        std::cout << "扇叶角度: " << (blade_angle * 180.0 / CV_PI) << " 度" << std::endl;
    }
    
    return success;
}

bool RuneDetector::processFrame(const cv::Mat& frame, cv::Mat& result) {
    if (frame.empty()) {
        return false;
    }
    
    // 预处理得到mask
    cv::Mat mask = preprocessImage(frame);
    
    // 第一帧或未找到时检测R标志
    if (!r_center_found_) {
        if (detectRCenter(mask, r_center_)) {
            r_center_found_ = true;
            std::cout << "========== R标志锁定成功 ==========" << std::endl;
        } else {
            std::cout << "未检测到R标志，将在下一帧继续尝试..." << std::endl;
            
            // 即使没找到R标志，也显示当前帧
            result = frame.clone();
            cv::putText(result, "Searching for R marker...", cv::Point(10, 30),
                       cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);
            
            // 显示图像中心参考点
            cv::Point2f img_center(frame.cols / 2.0f, frame.rows / 2.0f);
            cv::circle(result, img_center, 5, cv::Scalar(0, 255, 255), -1);
            cv::circle(result, img_center, frame.cols * 0.4, cv::Scalar(0, 255, 255), 1);
            cv::putText(result, "Expected R position", img_center + cv::Point2f(10, -10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
            
            // 显示mask用于调试，并标记所有轮廓
            cv::Mat mask_display;
            cv::cvtColor(mask, mask_display, cv::COLOR_GRAY2BGR);
            
            // 在mask上标记所有轮廓及其旋转角度（用于调试）
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            for (size_t i = 0; i < contours.size(); i++) {
                if (contours[i].size() >= 5) {
                    cv::RotatedRect rect = cv::minAreaRect(contours[i]);
                    cv::Point2f vertices[4];
                    rect.points(vertices);
                    for (int j = 0; j < 4; j++) {
                        cv::line(mask_display, vertices[j], vertices[(j+1)%4], cv::Scalar(0, 255, 0), 1);
                    }
                    // 显示角度
                    float angle = rect.angle;
                    double rotation_angle = std::abs(angle);
                    if (rotation_angle > 45) rotation_angle = 90 - rotation_angle;
                    
                    cv::putText(mask_display, std::to_string((int)rotation_angle) + "'", 
                               rect.center, cv::FONT_HERSHEY_SIMPLEX, 0.4, 
                               cv::Scalar(255, 255, 0), 1);
                }
            }
            
            cv::hconcat(result, mask_display, result);
            
            return true;
        }
    }
    
    // 如果找到R中心，创建遮罩
    cv::Mat masked_image = mask;
    if (r_center_found_) {
        masked_image = createCircleMask(mask, r_center_, mask_circle_radius_);
    }
    
    // 检测扇叶
    std::vector<std::vector<cv::Point>> blades;
    if (detectBlades(masked_image, blades)) {
        std::cout << "检测到 " << blades.size() << " 个扇叶" << std::endl;
        
        // 选择第一个检测到的扇叶作为激活扇叶（实际应根据规则判断）
        if (!blades.empty()) {
            cv::Moments m = cv::moments(blades[0]);
            if (m.m00 != 0) {
                active_blade_center_.x = m.m10 / m.m00;
                active_blade_center_.y = m.m01 / m.m00;
                
                // 获取扇叶的特征点用于solvePnP
                cv::RotatedRect ellipse = cv::fitEllipse(blades[0]);
                std::vector<cv::Point2f> imagePoints;
                
                // 使用椭圆的4个点作为特征点
                float angle = ellipse.angle * CV_PI / 180.0;
                for (int i = 0; i < 4; i++) {
                    float theta = i * CV_PI / 2 + angle;
                    cv::Point2f pt;
                    pt.x = ellipse.center.x + ellipse.size.width/2 * cos(theta);
                    pt.y = ellipse.center.y + ellipse.size.height/2 * sin(theta);
                    imagePoints.push_back(pt);
                }
                
                // 解算3D位置
                solvePnPForBlade(imagePoints, active_blade_3d_);
            }
        }
    } else {
        std::cout << "本帧未检测到扇叶" << std::endl;
    }
    
    // 可视化结果
    result = frame.clone();
    
    // 绘制R标志
    if (r_center_found_) {
        // 绘制R标志的minAreaRect（帮助验证不旋转特性）
        cv::circle(result, r_center_, 10, cv::Scalar(0, 0, 255), -1);  // 红色实心圆
        cv::circle(result, r_center_, mask_circle_radius_, cv::Scalar(255, 0, 0), 2);  // 蓝色遮罩圆
        
        // 绘制十字标记
        int cross_size = 15;
        cv::line(result, r_center_ - cv::Point2f(cross_size, 0), 
                r_center_ + cv::Point2f(cross_size, 0), cv::Scalar(0, 0, 255), 2);
        cv::line(result, r_center_ - cv::Point2f(0, cross_size), 
                r_center_ + cv::Point2f(0, cross_size), cv::Scalar(0, 0, 255), 2);
        
        cv::putText(result, "R (No Rotation)", r_center_ + cv::Point2f(15, -10), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        
        // 绘制从R标志到扇叶的连线（显示角度关系）
        for (const auto& blade : blades) {
            cv::Moments m = cv::moments(blade);
            if (m.m00 != 0) {
                cv::Point2f blade_center(m.m10 / m.m00, m.m01 / m.m00);
                cv::line(result, r_center_, blade_center, cv::Scalar(255, 255, 0), 1);
            }
        }
    }
    
    // 绘制检测到的扇叶
    for (size_t i = 0; i < blades.size(); i++) {
        std::vector<std::vector<cv::Point>> temp = {blades[i]};
        
        // 第一个扇叶用绿色（激活扇叶），其他用黄色
        cv::Scalar color = (i == 0) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 255, 255);
        cv::drawContours(result, temp, 0, color, 2);
        
        // 绘制扇叶中心
        cv::Moments m = cv::moments(blades[i]);
        if (m.m00 != 0) {
            cv::Point2f center(m.m10 / m.m00, m.m01 / m.m00);
            cv::circle(result, center, 5, color, -1);
            
            // 绘制扇叶的minAreaRect（显示旋转）
            if (blades[i].size() >= 5) {
                cv::RotatedRect blade_rect = cv::minAreaRect(blades[i]);
                cv::Point2f vertices[4];
                blade_rect.points(vertices);
                for (int j = 0; j < 4; j++) {
                    cv::line(result, vertices[j], vertices[(j+1)%4], color, 1);
                }
                
                // 标注扇叶旋转角度
                std::string angle_label = "Angle:" + std::to_string((int)blade_rect.angle) + "'";
                cv::putText(result, angle_label, center + cv::Point2f(10, 25),
                           cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
            }
            
            // 标注扇叶编号
            std::string label = "Blade " + std::to_string(i + 1);
            cv::putText(result, label, center + cv::Point2f(10, -10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
        }
    }
    
    // 显示mask用于调试
    cv::Mat mask_display;
    cv::cvtColor(masked_image, mask_display, cv::COLOR_GRAY2BGR);
    
    // 在mask上也标记R中心
    if (r_center_found_) {
        cv::circle(mask_display, r_center_, 10, cv::Scalar(0, 0, 255), -1);
        cv::circle(mask_display, r_center_, mask_circle_radius_, cv::Scalar(255, 0, 0), 2);
        
        // 绘制十字标记
        int cross_size = 15;
        cv::line(mask_display, r_center_ - cv::Point2f(cross_size, 0), 
                r_center_ + cv::Point2f(cross_size, 0), cv::Scalar(0, 0, 255), 2);
        cv::line(mask_display, r_center_ - cv::Point2f(0, cross_size), 
                r_center_ + cv::Point2f(0, cross_size), cv::Scalar(0, 0, 255), 2);
    }
    
    cv::hconcat(result, mask_display, result);
    
    return true;
}