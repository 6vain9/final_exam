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
    
    // 获取激活扇叶的3D坐标（相机坐标系）
    cv::Point3f getActiveBlade3DPos() const { return active_blade_3d_cam_; }
    
    // 获取激活扇叶的3D坐标（世界坐标系，以R为原点）
    cv::Point3f getActiveBlade3DPosWorld() const { return active_blade_3d_world_; }

private:
    // 图像预处理
    cv::Mat preprocessImage(const cv::Mat& img);
    
    // 检测R标志
    bool detectRCenter(const cv::Mat& mask, cv::Point2f& r_center);
    
    // 创建圆形遮罩
    cv::Mat createCircleMask(const cv::Mat& mask, const cv::Point2f& center, int radius);
    
    // 从R标志轮廓提取特征点用于solvePnP
    bool extractRFeaturePoints(const cv::Mat& mask, const cv::Point2f& r_center,
                                std::vector<cv::Point2f>& feature_points);
    
    // 检测扇叶
    bool detectBlades(const cv::Mat& mask, std::vector<std::vector<cv::Point>>& blades);
    
    // 从扇叶轮廓提取特征点
    bool extractBladeFeaturePoints(const std::vector<cv::Point>& contour,
                                    std::vector<cv::Point2f>& feature_points);
    
    // 计算轮廓圆度
    double computeCircularity(const std::vector<cv::Point>& contour);
    
    // 计算轮廓填充度
    double computeFillRatio(const cv::Mat& mask, const std::vector<cv::Point>& contour);
    
    // 使用solvePnP解算扇叶3D位置
    bool solvePnPForBlade(const std::vector<cv::Point2f>& imagePoints, 
                          cv::Point3f& position_cam,
                          cv::Point3f& position_world);
    
    // 使用solvePnP解算R标志的位姿
    bool solvePnPForR(const std::vector<cv::Point2f>& imagePoints, cv::Mat& rvec, cv::Mat& tvec);
    
    // 根据扇叶在图像中的位置估算其角度
    double estimateBladeAngle(const cv::Point2f& blade_center);
    
    // 将相机坐标系的点转换到世界坐标系（以R为原点）
    cv::Point3f cameraToWorld(const cv::Point3f& point_cam);
    
    // 将世界坐标系的点转换到相机坐标系
    cv::Point3f worldToCamera(const cv::Point3f& point_world);
    
    // 验证3D位置解算的准确度
    struct ValidationResult {
        bool valid;
        double reprojection_error;
        double distance_to_center;
        double distance_error;
        double z_coordinate;
        std::string message;
    };
    
    ValidationResult validate3DPosition(
        const std::vector<cv::Point3f>& objectPoints,
        const std::vector<cv::Point2f>& imagePoints,
        const cv::Mat& rvec,
        const cv::Mat& tvec,
        const cv::Point3f& position_3d
    );
    
    // 物理尺寸常量（根据规则手册）
    static constexpr float R_RADIUS = 53.0f;           // R标志半径 (106mm直径)
    static constexpr float BLADE_RING_RADIUS = 152.0f; // 扇叶圆环半径 (304mm直径)
    static constexpr float BLADE_DISTANCE = 700.0f;    // 扇叶中心到R中心的距离
    
    // HSV阈值参数
    cv::Scalar lower_hsv_;
    cv::Scalar upper_hsv_;
    
    // 相机参数
    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;
    
    // R标志位姿（世界坐标系到相机坐标系的变换）
    cv::Mat r_rvec_;
    cv::Mat r_tvec_;
    cv::Mat r_rotation_matrix_;  // 旋转矩阵（由rvec计算得到）
    bool r_pose_computed_;
    
    // R标志中心
    cv::Point2f r_center_;
    bool r_center_found_;
    
    // 激活扇叶信息
    cv::Point2f active_blade_center_;
    cv::Point3f active_blade_3d_cam_;    // 相机坐标系
    cv::Point3f active_blade_3d_world_;  // 世界坐标系
    
    // 遮罩圆半径
    int mask_circle_radius_;
};

#endif // RUNE_DETECTOR_H