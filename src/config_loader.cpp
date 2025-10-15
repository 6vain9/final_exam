#include "../include/config_loader.h"
#include <iostream>

ConfigLoader::ConfigLoader(const std::string& config_file) 
    : config_file_(config_file) {
}

bool ConfigLoader::load() {
    try {
        YAML::Node config = YAML::LoadFile(config_file_);
        
        if (!loadCameraConfig(config["camera"])) return false;
        if (!loadHSVThreshold(config["hsv_threshold"])) return false;
        if (!loadPreprocessingConfig(config["preprocessing"])) return false;
        if (!loadDetectionConfig(config["detection"])) return false;
        if (!loadRuneParams(config["rune_params"])) return false;
        
        std::cout << "Configuration loaded successfully from " << config_file_ << std::endl;
        return true;
        
    } catch (const YAML::Exception& e) {
        std::cerr << "Error loading config file: " << e.what() << std::endl;
        return false;
    }
}

bool ConfigLoader::loadCameraConfig(const YAML::Node& node) {
    if (!node) return false;
    
    try {
        double fx = node["matrix"]["fx"].as<double>();
        double fy = node["matrix"]["fy"].as<double>();
        double cx = node["matrix"]["cx"].as<double>();
        double cy = node["matrix"]["cy"].as<double>();
        
        camera_config_.camera_matrix = (cv::Mat_<double>(3, 3) << 
            fx, 0.0, cx,
            0.0, fy, cy,
            0.0, 0.0, 1.0);
        
        double k1 = node["distortion"]["k1"].as<double>();
        double k2 = node["distortion"]["k2"].as<double>();
        double p1 = node["distortion"]["p1"].as<double>();
        double p2 = node["distortion"]["p2"].as<double>();
        double k3 = node["distortion"]["k3"].as<double>();
        
        camera_config_.dist_coeffs = (cv::Mat_<double>(1, 5) << k1, k2, p1, p2, k3);
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading camera config: " << e.what() << std::endl;
        return false;
    }
}

bool ConfigLoader::loadHSVThreshold(const YAML::Node& node) {
    if (!node) return false;
    
    try {
        int h_lower = node["lower"]["h"].as<int>();
        int s_lower = node["lower"]["s"].as<int>();
        int v_lower = node["lower"]["v"].as<int>();
        
        int h_upper = node["upper"]["h"].as<int>();
        int s_upper = node["upper"]["s"].as<int>();
        int v_upper = node["upper"]["v"].as<int>();
        
        hsv_threshold_.lower = cv::Scalar(h_lower, s_lower, v_lower);
        hsv_threshold_.upper = cv::Scalar(h_upper, s_upper, v_upper);
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading HSV threshold: " << e.what() << std::endl;
        return false;
    }
}

bool ConfigLoader::loadPreprocessingConfig(const YAML::Node& node) {
    if (!node) return false;
    
    try {
        preprocessing_config_.bilateral_d = node["bilateral_filter"]["d"].as<int>();
        preprocessing_config_.bilateral_sigma_color = node["bilateral_filter"]["sigma_color"].as<int>();
        preprocessing_config_.bilateral_sigma_space = node["bilateral_filter"]["sigma_space"].as<int>();
        preprocessing_config_.v_threshold = node["v_threshold"].as<int>();
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading preprocessing config: " << e.what() << std::endl;
        return false;
    }
}

bool ConfigLoader::loadDetectionConfig(const YAML::Node& node) {
    if (!node) return false;
    
    try {
        detection_config_.r_marker_min_area = node["r_marker"]["min_area"].as<double>();
        detection_config_.r_marker_max_area = node["r_marker"]["max_area"].as<double>();
        
        detection_config_.blade_min_area = node["blade"]["min_area"].as<double>();
        detection_config_.blade_min_circularity = node["blade"]["min_circularity"].as<double>();
        detection_config_.blade_max_circularity = node["blade"]["max_circularity"].as<double>();
        detection_config_.blade_min_child_contours = node["blade"]["min_child_contours"].as<int>();
        detection_config_.blade_min_white_pixels = node["blade"]["min_white_pixels"].as<int>();
        detection_config_.blade_min_fill_ratio = node["blade"]["min_fill_ratio"].as<double>();
        
        detection_config_.mask_circle_radius = node["mask_circle_radius"].as<int>();
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading detection config: " << e.what() << std::endl;
        return false;
    }
}

bool ConfigLoader::loadRuneParams(const YAML::Node& node) {
    if (!node) return false;
    
    try {
        rune_params_.r_radius = node["r_marker"]["radius"].as<float>();
        rune_params_.blade_ring_radius = node["blade"]["ring_radius"].as<float>();
        rune_params_.blade_distance_to_center = node["blade"]["distance_to_center"].as<float>();
        rune_params_.prediction_time_ahead = node["prediction"]["time_ahead"].as<double>();
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading rune params: " << e.what() << std::endl;
        return false;
    }
}