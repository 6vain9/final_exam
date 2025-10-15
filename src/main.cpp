#include "../include/rune_detector.h"
#include "../include/rune_predictor.h"
#include "../include/config_loader.h"
#include <iostream>
#include <string>
#include <iomanip>

int main() {
    // åŠ è½½é…ç½®æ–‡ä»¶
    ConfigLoader config("../config.yaml");
    if (!config.load()) {
        std::cerr << "Failed to load configuration file!" << std::endl;
        return -1;
    }
    
    RuneDetector detector;
    RunePredictor predictor;
    
    // è®¾ç½®é…ç½®
    detector.setConfig(config.getHSVThreshold(),
                      config.getPreprocessingConfig(),
                      config.getDetectionConfig(),
                      config.getRuneParams());
    
    detector.initCameraParams(config.getCameraConfig().camera_matrix,
                             config.getCameraConfig().dist_coeffs);
    
    std::string video_path = "../video/rune.avi";
    cv::VideoCapture cap(video_path);
    
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open video file " << video_path << std::endl;
        return -1;
    }
    
    double fps = cap.get(cv::CAP_PROP_FPS);
    double frame_time = 1.0 / fps;
    
    std::cout << "\n=== Rune Detection & Prediction ===\n";
    std::cout << "Video: " << video_path << std::endl;
    std::cout << "Resolution: " << cap.get(cv::CAP_PROP_FRAME_WIDTH) 
              << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << std::endl;
    std::cout << "FPS: " << fps << std::endl;
    std::cout << "\nControls:\n";
    std::cout << "  Space - Pause/Resume\n";
    std::cout << "  'q'/ESC - Quit\n";
    std::cout << "  's' - Save current frame\n";
    std::cout << "  'r' - Reset detector\n";
    std::cout << "===================================\n\n";
    
    cv::Mat frame, result;
    int frame_count = 0;
    bool paused = false;
    double current_time = 0.0;
    
    // é¢„æµ‹ç›¸å…³å˜é‡
    const double PREDICT_TIME = config.getRuneParams().prediction_time_ahead;
    double predicted_theta = 0.0;
    cv::Point3f predicted_pos_world;
    
    while (true) {
        if (!paused) {
            cap >> frame;
            
            if (frame.empty()) {
                std::cout << "\nVideo finished. Total frames: " << frame_count << std::endl;
                break;
            }
            
            frame_count++;
            current_time = frame_count * frame_time;
            
            if (detector.processFrame(frame, result)) {
                // æ·»åŠ å¸§ä¿¡æ¯
                std::string frame_info = "Frame: " + std::to_string(frame_count) + 
                                        " | Time: " + std::to_string(current_time).substr(0, 5) + "s";
                cv::putText(result, frame_info, cv::Point(10, 30), 
                           cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
                
                // æ˜¾ç¤ºRä¸­å¿ƒ
                cv::Point2f r_center = detector.getRCenter();
                if (r_center.x > 0 && r_center.y > 0) {
                    std::string r_info = "R Center: (" + 
                                        std::to_string((int)r_center.x) + ", " + 
                                        std::to_string((int)r_center.y) + ")";
                    cv::putText(result, r_info, cv::Point(10, 60), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
                }
                
                // æ˜¾ç¤ºæ‰‡å¶ä¿¡æ¯
                cv::Point2f blade_center = detector.getActiveBladeCenter();
                double blade_angle = detector.getBladeAngle();
                
                if (blade_center.x > 0 && blade_center.y > 0) {
                    // æ·»åŠ è§‚æµ‹æ•°æ®
                    predictor.addObservation(blade_angle, current_time);
                    
                    std::string blade_info = "Blade: (" + 
                                            std::to_string((int)blade_center.x) + ", " + 
                                            std::to_string((int)blade_center.y) + ")";
                    cv::putText(result, blade_info, cv::Point(10, 90), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 1);
                    
                    // æ˜¾ç¤ºå½“å‰è§’åº¦
                    std::stringstream ss_angle;
                    ss_angle << std::fixed << std::setprecision(2);
                    ss_angle << "Angle: " << (blade_angle * 180.0 / M_PI) << " deg";
                    cv::putText(result, ss_angle.str(), cv::Point(10, 120), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
                    
                    // æ˜¾ç¤º3Dä½ç½®ï¼ˆä¸–ç•Œåæ ‡ç³»ï¼‰
                    cv::Point3f pos_3d_world = detector.getActiveBlade3DPosWorld();
                    std::stringstream ss_world;
                    ss_world << std::fixed << std::setprecision(1);
                    ss_world << "3D: (" << pos_3d_world.x << ", " 
                             << pos_3d_world.y << ", " << pos_3d_world.z << ") mm";
                    cv::putText(result, ss_world.str(), cv::Point(10, 150), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 255), 1);
                    
                    // æ˜¾ç¤ºEKFçŠ¶æ€
                    std::string ekf_status = predictor.isInitialized() ? 
                                            "EKF: Ready" : "EKF: Initializing...";
                    cv::Scalar ekf_color = predictor.isInitialized() ? 
                                          cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
                    cv::putText(result, ekf_status, cv::Point(10, 180), 
                               cv::FONT_HERSHEY_SIMPLEX, 0.5, ekf_color, 1);
                    
                    // å®žæ—¶é¢„æµ‹
                    if (predictor.isInitialized()) {
                        if (predictor.predict(PREDICT_TIME, predicted_theta)) {
                            predicted_pos_world = predictor.getPredicted3DPosition(predicted_theta);
                            
                            // æ˜¾ç¤ºé¢„æµ‹ç»“æžœ
                            std::stringstream ss_pred;
                            ss_pred << std::fixed << std::setprecision(2);
                            ss_pred << "Predicted (t+" << PREDICT_TIME << "s): " 
                                    << (predicted_theta * 180.0 / M_PI) << " deg";
                            cv::putText(result, ss_pred.str(), cv::Point(10, 210), 
                                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 1);
                            
                            std::stringstream ss_pred_pos;
                            ss_pred_pos << std::fixed << std::setprecision(1);
                            ss_pred_pos << "Predicted 3D: (" << predicted_pos_world.x 
                                        << ", " << predicted_pos_world.y 
                                        << ", " << predicted_pos_world.z << ") mm";
                            cv::putText(result, ss_pred_pos.str(), cv::Point(10, 240), 
                                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 1);
                            
                            // ç»˜åˆ¶é¢„æµ‹ä½ç½®
                            if (r_center.x > 0 && r_center.y > 0) {
                                float pred_pixel_x = r_center.x + 
                                    cv::norm(blade_center - r_center) * cos(predicted_theta);
                                float pred_pixel_y = r_center.y + 
                                    cv::norm(blade_center - r_center) * sin(predicted_theta);
                                cv::Point2f pred_pixel(pred_pixel_x, pred_pixel_y);
                                
                                cv::circle(result, pred_pixel, 8, cv::Scalar(0, 128, 255), 2);
                                cv::line(result, r_center, pred_pixel, cv::Scalar(0, 128, 255), 2);
                                cv::putText(result, "Predicted", pred_pixel + cv::Point2f(10, -10),
                                           cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 128, 255), 1);
                            }
                        }
                    }
                }
                
                cv::imshow("Rune Detection & Prediction", result);
            }
        }
        
        int key = cv::waitKey(paused ? 0 : 30);
        if (key == 'q' || key == 27) {
            break;
        } else if (key == ' ') {
            paused = !paused;
            std::cout << (paused ? "[Paused]" : "[Resumed]") << std::endl;
        } else if (key == 's') {
            std::string filename = "frame_" + std::to_string(frame_count) + ".jpg";
            cv::imwrite(filename, result);
            std::cout << "Saved: " << filename << std::endl;
        } else if (key == 'r') {
            std::cout << "Resetting detector..." << std::endl;
            detector = RuneDetector();
            detector.setConfig(config.getHSVThreshold(),
                              config.getPreprocessingConfig(),
                              config.getDetectionConfig(),
                              config.getRuneParams());
            detector.initCameraParams(config.getCameraConfig().camera_matrix,
                                     config.getCameraConfig().dist_coeffs);
            predictor.reset();
        }
    }
    
    cap.release();
    cv::destroyAllWindows();
    
    return 0;
}