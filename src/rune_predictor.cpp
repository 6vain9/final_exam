#include "../include/rune_predictor.h"
#include <iostream>
#include <cmath>

RunePredictor::RunePredictor() 
    : initialized_(false)
    , last_timestamp_(0.0)
    , first_timestamp_(0.0)
    , first_theta_(0.0) {
    
    // 初始化状态向量 [a, ω, φ, θ]
    x_ = cv::Mat::zeros(4, 1, CV_64F);
    x_.at<double>(0) = 0.9;      // a 初始值
    x_.at<double>(1) = 1.942;    // ω 初始值
    x_.at<double>(2) = 0.0;      // φ 初始值
    x_.at<double>(3) = 0.0;      // θ 初始值
    
    // 初始化协方差矩阵
    P_ = cv::Mat::eye(4, 4, CV_64F);
    P_.at<double>(0, 0) = 0.05;
    P_.at<double>(1, 1) = 0.01;
    P_.at<double>(2, 2) = 1.0;
    P_.at<double>(3, 3) = 0.1;
    
    // 过程噪声
    Q_ = cv::Mat::eye(4, 4, CV_64F);
    Q_.at<double>(0, 0) = 1e-6;
    Q_.at<double>(1, 1) = 1e-6;
    Q_.at<double>(2, 2) = 1e-6;
    Q_.at<double>(3, 3) = 0.001;
    
    // 观测噪声
    R_ = cv::Mat::zeros(1, 1, CV_64F);
    R_.at<double>(0, 0) = 0.01;
}

void RunePredictor::reset() {
    initialized_ = false;
    observations_.clear();
    last_timestamp_ = 0.0;
    first_timestamp_ = 0.0;
    first_theta_ = 0.0;
    
    x_.at<double>(0) = 0.9;
    x_.at<double>(1) = 1.942;
    x_.at<double>(2) = 0.0;
    x_.at<double>(3) = 0.0;
    
    P_ = cv::Mat::eye(4, 4, CV_64F);
    P_.at<double>(0, 0) = 0.05;
    P_.at<double>(1, 1) = 0.01;
    P_.at<double>(2, 2) = 1.0;
    P_.at<double>(3, 3) = 0.1;
}

double RunePredictor::normalizeAngle(double angle) {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
}

void RunePredictor::addObservation(double theta, double timestamp) {
    theta = normalizeAngle(theta);
    
    if (observations_.empty()) {
        first_timestamp_ = timestamp;
        first_theta_ = theta;
    }
    
    Observation obs;
    obs.theta = theta;
    obs.timestamp = timestamp;
    observations_.push_back(obs);
    
    if (observations_.size() > MAX_HISTORY) {
        observations_.pop_front();
    }
    
    // 初始化
    if (!initialized_ && observations_.size() >= MIN_OBSERVATIONS) {
        initialize();
    }
    
    // EKF更新
    if (initialized_) {
        double dt = timestamp - last_timestamp_;
        if (dt > 0) {
            ekfPredict(dt);
        }
        
        ekfUpdate(theta);
        last_timestamp_ = timestamp;
    }
}

void RunePredictor::initialize() {
    if (observations_.size() < 2) {
        return;
    }
    
    // 计算平均角速度
    double total_angle_change = 0.0;
    double total_time = 0.0;
    
    for (size_t i = 1; i < observations_.size(); i++) {
        double dtheta = observations_[i].theta - observations_[i-1].theta;
        dtheta = normalizeAngle(dtheta);
        double dt = observations_[i].timestamp - observations_[i-1].timestamp;
        
        total_angle_change += dtheta;
        total_time += dt;
    }
    
    double avg_speed = total_angle_change / total_time;
    
    // 估计参数
    double b_est = std::max(1.045, std::min(1.310, avg_speed));
    double a_est = 2.090 - b_est;
    a_est = std::max(0.780, std::min(1.045, a_est));
    
    // 更新状态
    x_.at<double>(0) = a_est;
    x_.at<double>(1) = 1.942;
    x_.at<double>(2) = 0.0;
    x_.at<double>(3) = observations_.back().theta;
    
    last_timestamp_ = observations_.back().timestamp;
    initialized_ = true;
    
    std::cout << "EKF initialized (a=" << a_est << ", b=" << b_est << ")" << std::endl;
}

void RunePredictor::ekfPredict(double dt) {
    double a = x_.at<double>(0);
    double w = x_.at<double>(1);
    double phi = x_.at<double>(2);
    double theta = x_.at<double>(3);
    double b = 2.090 - a;
    
    // 计算角度变化
    double cos_wdt_phi = cos(w * dt + phi);
    double cos_phi = cos(phi);
    double dtheta = -a / w * (cos_wdt_phi - cos_phi) + b * dt;
    
    // 更新状态
    cv::Mat x_pred = x_.clone();
    x_pred.at<double>(3) = normalizeAngle(theta + dtheta);
    
    // 计算雅可比矩阵
    cv::Mat F = computeJacobianF(dt);
    
    // 协方差预测
    P_ = F * P_ * F.t() + Q_;
    
    x_ = x_pred;
}

void RunePredictor::ekfUpdate(double measurement) {
    cv::Mat H = computeJacobianH();
    
    // 创新
    double y = normalizeAngle(measurement - x_.at<double>(3));
    cv::Mat y_mat = (cv::Mat_<double>(1, 1) << y);
    
    // 创新协方差
    cv::Mat S = H * P_ * H.t() + R_;
    
    // 卡尔曼增益
    cv::Mat K = P_ * H.t() * S.inv();
    
    // 状态更新
    x_ = x_ + K * y_mat;
    x_.at<double>(3) = normalizeAngle(x_.at<double>(3));
    
    // 协方差更新
    cv::Mat I = cv::Mat::eye(4, 4, CV_64F);
    P_ = (I - K * H) * P_;
}

cv::Mat RunePredictor::computeJacobianF(double dt) {
    double a = x_.at<double>(0);
    double w = x_.at<double>(1);
    double phi = x_.at<double>(2);
    
    cv::Mat F = cv::Mat::eye(4, 4, CV_64F);
    
    F.at<double>(3, 0) = -1.0/w * (cos(w*dt + phi) - cos(phi)) - dt;
    F.at<double>(3, 1) = a/(w*w) * (cos(w*dt + phi) - cos(phi)) 
                        + a/w * dt * sin(w*dt + phi);
    F.at<double>(3, 2) = -a/w * (-sin(w*dt + phi) + sin(phi));
    
    return F;
}

cv::Mat RunePredictor::computeJacobianH() {
    cv::Mat H = cv::Mat::zeros(1, 4, CV_64F);
    H.at<double>(0, 3) = 1.0;
    return H;
}

bool RunePredictor::predict(double dt_predict, double& predicted_theta) {
    if (!initialized_) {
        return false;
    }
    
    double a = x_.at<double>(0);
    double w = x_.at<double>(1);
    double phi = x_.at<double>(2);
    double theta = x_.at<double>(3);
    double b = 2.090 - a;
    
    // 计算预测角度
    double cos_wdt_phi = cos(w * dt_predict + phi);
    double cos_phi = cos(phi);
    double dtheta = -a / w * (cos_wdt_phi - cos_phi) + b * dt_predict;
    
    predicted_theta = normalizeAngle(theta + dtheta);
    
    return true;
}

cv::Point3f RunePredictor::getPredicted3DPosition(double predicted_theta, double radius) {
    float x = radius * cos(predicted_theta);
    float y = radius * sin(predicted_theta);
    float z = 0.0f;
    
    return cv::Point3f(x, y, z);
}