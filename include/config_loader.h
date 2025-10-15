#ifndef CONFIG_LOADER_H
#define CONFIG_LOADER_H

#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>
#include <string>

struct CameraConfig {
    cv::Mat camera_matrix;
    cv::Mat dist_coeffs;
};

struct HSVThreshold {
    cv::Scalar lower;
    cv::Scalar upper;
};

struct PreprocessingConfig {
    int bilateral_d;
    int bilateral_sigma_color;
    int bilateral_sigma_space;
    int v_threshold;
};

struct DetectionConfig {
    // R标志
    double r_marker_min_area;
    double r_marker_max_area;
    
    // 扇叶
    double blade_min_area;
    double blade_min_circularity;
    double blade_max_circularity;
    int blade_min_child_contours;
    int blade_min_white_pixels;
    double blade_min_fill_ratio;
    
    // 遮罩
    int mask_circle_radius;
};

struct RuneParams {
    // R标志
    float r_radius;
    
    // 扇叶
    float blade_ring_radius;
    float blade_distance_to_center;
    
    // 预测
    double prediction_time_ahead;
};

class ConfigLoader {
public:
    ConfigLoader(const std::string& config_file);
    
    bool load();
    
    const CameraConfig& getCameraConfig() const { return camera_config_; }
    const HSVThreshold& getHSVThreshold() const { return hsv_threshold_; }
    const PreprocessingConfig& getPreprocessingConfig() const { return preprocessing_config_; }
    const DetectionConfig& getDetectionConfig() const { return detection_config_; }
    const RuneParams& getRuneParams() const { return rune_params_; }

private:
    std::string config_file_;
    
    CameraConfig camera_config_;
    HSVThreshold hsv_threshold_;
    PreprocessingConfig preprocessing_config_;
    DetectionConfig detection_config_;
    RuneParams rune_params_;
    
    bool loadCameraConfig(const YAML::Node& node);
    bool loadHSVThreshold(const YAML::Node& node);
    bool loadPreprocessingConfig(const YAML::Node& node);
    bool loadDetectionConfig(const YAML::Node& node);
    bool loadRuneParams(const YAML::Node& node);
};

#endif // CONFIG_LOADER_H