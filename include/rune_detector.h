#ifndef RUNE_DETECTOR_H
#define RUNE_DETECTOR_H

#include <opencv2/opencv.hpp>
#include <vector>

class RuneDetector {
public:
    // 构造函数
    RuneDetector();
    
    // 初始化相机参数
    void initCameraParams(const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs);
    
    // 处理单帧图像
    bool processFrame(const cv::Mat& frame, cv::Mat& result);
    
    // 获取R标志中心
    cv::Point2f getRCenter() const { return r_center_; }
    
    // 获取激活扇叶中心
    cv::Point2f getActiveBladeCenter() const { return active_blade_center_; }
    
    // 获取激活扇叶的3D坐标
    cv::Point3f getActiveBlade3DPos() const { return active_blade_3d_; }

private:
    // 图像预处理
    cv::Mat preprocessImage(const cv::Mat& img);
    
    // 检测R标志
    bool detectRCenter(const cv::Mat& mask, cv::Point2f& r_center);
    
    // 创建圆形遮罩
    cv::Mat createCircleMask(const cv::Mat& mask, const cv::Point2f& center, int radius);
    
    // 检测扇叶
    bool detectBlades(const cv::Mat& mask, std::vector<std::vector<cv::Point>>& blades);
    
    // 计算轮廓圆度
    double computeCircularity(const std::vector<cv::Point>& contour);
    
    // 计算轮廓填充度
    double computeFillRatio(const cv::Mat& mask, const std::vector<cv::Point>& contour);
    
    // 使用solvePnP解算3D位置
    bool solvePnPForBlade(const std::vector<cv::Point2f>& imagePoints, cv::Point3f& position);
    
    // 使用solvePnP解算R标志的位姿
    bool solvePnPForR(const std::vector<cv::Point2f>& imagePoints, cv::Mat& rvec, cv::Mat& tvec);
    
    // 根据扇叶在图像中的位置估算其角度
    double estimateBladeAngle(const cv::Point2f& blade_center);
    
    // HSV阈值参数
    cv::Scalar lower_hsv_;
    cv::Scalar upper_hsv_;
    
    // 相机参数
    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;
    
    // R标志中心
    cv::Point2f r_center_;
    bool r_center_found_;
    
    // 激活扇叶信息
    cv::Point2f active_blade_center_;
    cv::Point3f active_blade_3d_;
    
    // 遮罩圆半径
    int mask_circle_radius_;
};

#endif // RUNE_DETECTOR_H