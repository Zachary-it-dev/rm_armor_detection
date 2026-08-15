#include "armor_detector.h"
#include <iostream>

int main() {
    ArmorDetector detector;

    // 打开摄像头（0为默认摄像头，若失败可尝试1）
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "无法打开摄像头！" << std::endl;
        return -1;
    }

    // 设置分辨率（可选）
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    cv::Mat frame;
    std::string current_color = "blue"; // 默认检测蓝色，按 'r' 切换红色

    while (true) {
        cap >> frame;
        if (frame.empty()) {
            std::cerr << "无法获取图像！" << std::endl;
            break;
        }

        // 检测装甲板（只返回装甲板，不返回灯条）
        std::vector<Armor> armors = detector.detect(frame, current_color);

        // 为了演示，这里没有灯条列表，只绘制装甲板
        std::vector<LightBar> empty_bars;
        cv::Mat result = detector.drawResults(frame, armors, empty_bars);

        // 显示信息
        cv::putText(result, "Color: " + current_color, cv::Point(10, 30),
            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 0), 2);
        cv::putText(result, "Armors: " + std::to_string(armors.size()), cv::Point(10, 60),
            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 0), 2);

        // 显示窗口
        cv::imshow("Original", frame);
        cv::imshow("Mask", detector.getMask());
        cv::imshow("Result", result);

        char key = cv::waitKey(1);
        if (key == 'q' || key == 'Q') break;
        else if (key == 'r' || key == 'R') {
            current_color = (current_color == "blue") ? "red" : "blue";
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}