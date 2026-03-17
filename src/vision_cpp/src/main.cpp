#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "cv_bridge/cv_bridge.h"
#include <thread>
#include <atomic>

#include <sl/Camera.hpp>
#include <opencv2/opencv.hpp>

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("zed_hardware_node");

    // --- DEPTH MODE(OPTIONAL) ---
    bool enable_depth_publish = true; 

    // Publishers
    auto image_pub = node->create_publisher<sensor_msgs::msg::Image>("zed/image_raw", 10);
    auto imu_pub = node->create_publisher<sensor_msgs::msg::Imu>("zed/imu_raw", 10);
    
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth_pub = nullptr;
    if (enable_depth_publish) {
        depth_pub = node->create_publisher<sensor_msgs::msg::Image>("zed/depth_map", 10);
    }

    // --- KHỞI TẠO CAMERA ZED ---
    sl::Camera zed;
    sl::InitParameters init_params;
    init_params.camera_resolution = sl::RESOLUTION::VGA; // Đủ nét cho YOLO, nhẹ cho mạng nội bộ
    init_params.camera_fps = 30;
    
    if (enable_depth_publish) {
        init_params.depth_mode = sl::DEPTH_MODE::PERFORMANCE;
        init_params.coordinate_units = sl::UNIT::METER;
    } else {
        init_params.depth_mode = sl::DEPTH_MODE::NONE; // neu k enable thi tắt hoàn toàn Depth để tối ưu CPU
    }

    if (zed.open(init_params) != sl::ERROR_CODE::SUCCESS) {
        RCLCPP_ERROR(node->get_logger(), "Loi: Khong the mo camera ZED!");
        rclcpp::shutdown();
        return 1;
    }

    // Các biến chứa dữ liệu của ZED
    sl::Mat zed_image, zed_depth;
    sl::SensorsData sensors_data;

    RCLCPP_INFO(node->get_logger(), "--- ZED HARDWARE NODE RUNNING ---");
    if (enable_depth_publish) RCLCPP_INFO(node->get_logger(), "-> Depth Map Publishing: ENABLED");

    // Tạo một biến cờ để kiểm soát việc dừng luồng IMU an toàn
    std::atomic<bool> is_running(true);

    // ==========================================================
    // THREAD 1: IMU
    // ==========================================================
    std::thread imu_thread([&]() {
        sl::SensorsData sensors_data;
        rclcpp::Rate imu_rate(400); // Ép tần số vòng lặp này chạy đúng 400 lần/giây

        while (rclcpp::ok() && is_running) {
            // Lấy dữ liệu IMU độc lập, không cần chờ zed.grab()
            if (zed.getSensorsData(sensors_data, sl::TIME_REFERENCE::CURRENT) == sl::ERROR_CODE::SUCCESS) {
                if (sensors_data.imu.is_available) {
                    sensor_msgs::msg::Imu imu_msg;
                    imu_msg.header.stamp = node->now();
                    imu_msg.header.frame_id = "zed_imu_link";

                    // Định hướng (Quaternion)
                    imu_msg.orientation.x = sensors_data.imu.pose.getOrientation().x;
                    imu_msg.orientation.y = sensors_data.imu.pose.getOrientation().y;
                    imu_msg.orientation.z = sensors_data.imu.pose.getOrientation().z;
                    imu_msg.orientation.w = sensors_data.imu.pose.getOrientation().w;

                    // Vận tốc góc (Angular Velocity - rad/s)
                    imu_msg.angular_velocity.x = sensors_data.imu.angular_velocity.x;
                    imu_msg.angular_velocity.y = sensors_data.imu.angular_velocity.y;
                    imu_msg.angular_velocity.z = sensors_data.imu.angular_velocity.z;

                    // Gia tốc tuyến tính (Linear Acceleration - m/s^2)
                    imu_msg.linear_acceleration.x = sensors_data.imu.linear_acceleration.x;
                    imu_msg.linear_acceleration.y = sensors_data.imu.linear_acceleration.y;
                    imu_msg.linear_acceleration.z = sensors_data.imu.linear_acceleration.z;

                    imu_pub->publish(imu_msg);
                }
            }
            imu_rate.sleep(); // Ngủ phần thời gian thừa để duy trì đúng 400Hz
        }
    });

    // ==========================================================
    // THREAD 2: CAMERA (ẢNH MÀU + DEPTH)
    // ==========================================================
    while (rclcpp::ok()) {
        if (zed.grab() == sl::ERROR_CODE::SUCCESS) {
            auto current_time = node->now();

            // -----------------------------------------------------------
            // TRÍCH XUẤT VÀ PUBLISH ẢNH MÀU (RGB)
            // -----------------------------------------------------------
            zed.retrieveImage(zed_image, sl::VIEW::LEFT, sl::MEM::CPU);
            cv::Mat cv_image(zed_image.getHeight(), zed_image.getWidth(), CV_8UC4, zed_image.getPtr<sl::uchar1>(sl::MEM::CPU));
            
            std_msgs::msg::Header img_header;
            img_header.stamp = current_time;
            img_header.frame_id = "zed_camera_center";
            
            // ZED xuất ảnh mặc định 4 kênh màu BGRA
            sensor_msgs::msg::Image::SharedPtr img_msg = cv_bridge::CvImage(img_header, "bgra8", cv_image).toImageMsg();
            image_pub->publish(*img_msg);


            // -----------------------------------------------------------
            // RÍCH XUẤT VÀ PUBLISH DEPTH MAP 
            // -----------------------------------------------------------
            if (enable_depth_publish) {
                // Lấy ma trận giá trị khoảng cách (Measure) thay vì ảnh trắng đen
                zed.retrieveMeasure(zed_depth, sl::MEASURE::DEPTH, sl::MEM::CPU);
                
                // Chuyển sang OpenCV format: 32-bit float, 1 channel (32FC1)
                cv::Mat cv_depth(zed_depth.getHeight(), zed_depth.getWidth(), CV_32FC1, zed_depth.getPtr<sl::float1>(sl::MEM::CPU));

                std_msgs::msg::Header depth_header;
                depth_header.stamp = current_time;
                depth_header.frame_id = "zed_camera_center";
                
                // Mã hóa '32FC1' báo cho ROS biết đây là ma trận số thực (khoảng cách thực tế)
                sensor_msgs::msg::Image::SharedPtr depth_msg = cv_bridge::CvImage(depth_header, "32FC1", cv_depth).toImageMsg();
                depth_pub->publish(*depth_msg);
            }

        }

        rclcpp::spin_some(node);
    }


    // --- DỌN DẸP ---
    is_running = false;       // Báo cho luồng IMU biết để dừng lại
    imu_thread.join();        // Đợi luồng IMU tắt hẳn rồi mới đóng camera

    zed.close();
    rclcpp::shutdown();
    return 0;
}