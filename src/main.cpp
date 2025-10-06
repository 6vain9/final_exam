#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <algorithm> // 需要包含 <algorithm> 头文件以使用 std::sort 和 std::swap

// 将半径设置为一个固定的常量
const int FIXED_RADIUS = 95;
// 用于存储'R'中心坐标的全局变量
cv::Point center_R;
// 用于确保只在第一帧检测'R'的标志
bool first_frame = true;

// 根据规则手册图4-37，定义目标的真实世界尺寸 (单位: 毫米 mm)
const float ARMOR_WIDTH_MM = 372.0f;
const float ARMOR_HEIGHT_MM = 382.0f;


int main() {
    std::string path = "../video/rune.avi";
    cv::VideoCapture cap(path);
    if (!cap.isOpened()) {
        std::cerr << "错误: 无法打开视频文件" << std::endl;
        return -1;
    }

    // 加载'R'的模板图像
    cv::Mat r_template = cv::imread("../img/R_template.png", cv::IMREAD_GRAYSCALE);
    if (r_template.empty()) {
        std::cerr << "警告: 无法加载 R_template.png. R标定位功能将不可用。" << std::endl;
    }


    cv::Mat cameraMatrix, distCoeffs;
    cv::FileStorage fs("../config/config.yaml", cv::FileStorage::READ); // 确保路径正确
    if (!fs.isOpened()) {
        std::cerr << "错误: 无法打开相机配置文件 config.yaml" << std::endl;
        return -1;
    }
    fs["cameraMatrix"] >> cameraMatrix;
    fs["distCoeffs"] >> distCoeffs;
    fs.release();
    std::cout << "相机参数加载成功!" << std::endl;

    std::vector<cv::Point3f> objectPoints;
    // 3D模型点的顺序：0:左上, 1:右上, 2:右下, 3:左下
    objectPoints.push_back(cv::Point3f(-ARMOR_WIDTH_MM / 2, -ARMOR_HEIGHT_MM / 2, 0));
    objectPoints.push_back(cv::Point3f( ARMOR_WIDTH_MM / 2, -ARMOR_HEIGHT_MM / 2, 0));
    objectPoints.push_back(cv::Point3f( ARMOR_WIDTH_MM / 2,  ARMOR_HEIGHT_MM / 2, 0));
    objectPoints.push_back(cv::Point3f(-ARMOR_WIDTH_MM / 2,  ARMOR_HEIGHT_MM / 2, 0));

    cv::Mat img;
    while (cap.read(img)) {
        if (img.empty()) {
            break;
        }

        // --- 颜色过滤部分 ---
        cv::Mat filtered_image, imgHSV, mask, mask_v, final_mask;
        cv::bilateralFilter(img, filtered_image, 9, 75, 75);
        cv::cvtColor(filtered_image, imgHSV, cv::COLOR_BGR2HSV);
        
        std::vector<cv::Mat> hsv_channels;
        cv::split(imgHSV, hsv_channels);
        cv::threshold(hsv_channels[2], mask_v, 200, 255, cv::THRESH_BINARY);
        
        cv::Scalar lower(86, 0, 149);
        cv::Scalar upper(110, 214, 255);
        cv::inRange(imgHSV, lower, upper, mask);
        cv::bitwise_and(mask_v, mask, final_mask);

        // --- R标定位与圆形遮罩 ---
        if (first_frame && !r_template.empty()) {
            cv::Mat gray_img;
            cv::cvtColor(img, gray_img, cv::COLOR_BGR2GRAY);
            cv::Mat match_result;
            cv::matchTemplate(gray_img, r_template, match_result, cv::TM_CCOEFF_NORMED);
            double minVal, maxVal;
            cv::Point minLoc, maxLoc;
            cv::minMaxLoc(match_result, &minVal, &maxVal, &minLoc, &maxLoc);
            center_R.x = maxLoc.x + r_template.cols / 2;
            center_R.y = maxLoc.y + r_template.rows / 2;
            first_frame = false;
            std::cout << "R的中心坐标已在第一帧确定: " << center_R << std::endl;
        }
        if (center_R.x > 0 && center_R.y > 0) {
            cv::Mat circle_mask = cv::Mat::zeros(final_mask.size(), CV_8UC1);
            cv::circle(circle_mask, center_R, FIXED_RADIUS, cv::Scalar(255), -1);
            cv::bitwise_not(circle_mask, circle_mask);
            cv::bitwise_and(final_mask, circle_mask, final_mask);
            cv::circle(img, center_R, 5, cv::Scalar(0, 255, 0), 2);
            cv::circle(img, center_R, FIXED_RADIUS, cv::Scalar(0, 255, 255), 2);
        }

        // --- 轮廓查找与筛选 ---
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(final_mask, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
        std::vector<std::vector<cv::Point>> final_contours;
        std::vector<cv::RotatedRect> bounding_boxs;
        std::vector<cv::Rect> boxs;
        for(int i = 0; i < contours.size(); i++){
            double area = cv::contourArea(contours[i]);
            if (hierarchy[i][2] == -1) continue;
            int child_count = 0;
            for(int child_idx = hierarchy[i][2]; child_idx != -1; child_idx = hierarchy[child_idx][0]) child_count++;
            double perimeter = cv::arcLength(contours[i], true);
            if (perimeter == 0) continue;
            double circularity = (4 * CV_PI * area) / (perimeter * perimeter);
            if (circularity < 0.73 || circularity > 0.84) continue;
            if(area > 600 && child_count > 3){
                final_contours.push_back(contours[i]);
                bounding_boxs.push_back(cv::minAreaRect(contours[i]));
                boxs.push_back(cv::boundingRect(contours[i]));
            }
        }

        // --- 绘制轮廓 ---
        cv::drawContours(img, final_contours, -1, cv::Scalar(255, 0, 255), 2); // 用紫色画轮廓以区分
        
        // --- 姿态解算与可视化 ---
        for(const auto& bounding_box : bounding_boxs){
            cv::Point2f rect_points[4];
            bounding_box.points(rect_points);

            // ==================== 核心修正部分 ====================
            // 1. 对角点进行排序，确保获得一个固定的顺序
            // 按y坐标排序，rect_points[0]和[1]是上面两个点，[2]和[3]是下面两个点
            std::sort(rect_points, rect_points + 4, [](const cv::Point2f& a, const cv::Point2f& b) {
                return a.y < b.y;
            });
            // 对上面两个点按x坐标排序，[0]是左上角, [1]是右上角
            if (rect_points[0].x > rect_points[1].x) {
                std::swap(rect_points[0], rect_points[1]);
            }
            // 对下面两个点按x坐标排序，[2]是左下角, [3]是右下角
            if (rect_points[2].x > rect_points[3].x) {
                std::swap(rect_points[2], rect_points[3]);
            }
            
            // 2. 按 objectPoints 的顺序（左上, 右上, 右下, 左下）来填充 imagePoints
            std::vector<cv::Point2f> imagePoints;
            imagePoints.push_back(rect_points[0]); // 左上
            imagePoints.push_back(rect_points[1]); // 右上
            imagePoints.push_back(rect_points[3]); // 右下
            imagePoints.push_back(rect_points[2]); // 左下
            // =======================================================

            // 调用 solvePnP
            cv::Mat rvec, tvec;
            cv::solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs, rvec, tvec);

            // 可视化结果
            std::vector<cv::Point3f> axesPoints = { {0,0,0}, {100,0,0}, {0,100,0}, {0,0,-100} };
            std::vector<cv::Point2f> projectedAxesPoints;
            cv::projectPoints(axesPoints, rvec, tvec, cameraMatrix, distCoeffs, projectedAxesPoints);
            
            // 在屏幕上显示3D坐标
            std::string position_text = cv::format("X:%.1f Y:%.1f Z:%.1f (mm)", tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
            cv::putText(img, position_text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 0), 2);
            
            cv::line(img, projectedAxesPoints[0], projectedAxesPoints[1], cv::Scalar(0, 0, 255), 3); // X轴-红
            cv::line(img, projectedAxesPoints[0], projectedAxesPoints[2], cv::Scalar(0, 255, 0), 3); // Y轴-绿
            cv::line(img, projectedAxesPoints[0], projectedAxesPoints[3], cv::Scalar(255, 0, 0), 3); // Z轴-蓝
        }

        for(const auto& box : boxs){
            cv::rectangle(img, box, cv::Scalar(0, 255, 0), 2);
        }
        // 计算并绘制质心（如果需要）
        if(!final_contours.empty()){
            cv::Moments M = cv::moments(final_contours[0]);
            if(M.m00 != 0) {
                cv::Point target_center(M.m10 / M.m00, M.m01 / M.m00);
                cv::circle(img, target_center, 4, cv::Scalar(0, 0, 0), cv::FILLED);
            }
        }
        
        cv::imshow("Video", img);
        cv::imshow("Video Mask", final_mask);

        int key = cv::waitKey(10); 
        if (key == 'q' || key == 27) { 
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
