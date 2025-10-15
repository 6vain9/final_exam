#ifndef RUNE_PREDICTOR_H
#define RUNE_PREDICTOR_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <deque>

class RunePredictor {
public:
    RunePredictor();
    
    // 添加观测数据（角度，单位：弧度）
    void addObservation(double theta, double timestamp);
    
    // 执行EKF预测
    bool predict(double dt_predict, double& predicted_theta);
    
    // 获取当前状态估计
    cv::Mat getState() const { return x_; }
    
    // 获取是否已初始化
    bool isInitialized() const { return initialized_; }
    
    // 重置预测器
    void reset();
    
    // 获取预测的3D位置（相对于R中心）
    cv::Point3f getPredicted3DPosition(double predicted_theta, double radius = 700.0);

private:
    // EKF初始化
    void initialize();
    
    // EKF预测步骤
    void ekfPredict(double dt);
    
    // EKF更新步骤
    void ekfUpdate(double measurement);
    
    // 计算状态转移雅可比矩阵
    cv::Mat computeJacobianF(double dt);
    
    // 计算观测雅可比矩阵
    cv::Mat computeJacobianH();
    
    // 归一化角度到 [-π, π]
    double normalizeAngle(double angle);
    
    // 状态向量 x = [a, ω, φ, θ]^T
    cv::Mat x_;
    
    // 状态协方差矩阵
    cv::Mat P_;
    
    // 过程噪声协方差
    cv::Mat Q_;
    
    // 观测噪声协方差
    cv::Mat R_;
    
    // 观测历史（用于初始化）
    struct Observation {
        double theta;
        double timestamp;
    };
    std::deque<Observation> observations_;
    
    // 初始化标志
    bool initialized_;
    
    // 最小观测数量（用于初始化）
    static constexpr int MIN_OBSERVATIONS = 10;
    
    // 最大观测历史长度
    static constexpr int MAX_HISTORY = 50;
    
    // 上一次更新的时间戳
    double last_timestamp_;
    
    // 第一次观测的时间戳
    double first_timestamp_;
    
    // 第一次观测的角度
    double first_theta_;
};

#endif // RUNE_PREDICTOR_H