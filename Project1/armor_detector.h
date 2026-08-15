#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

// 灯条结构体
struct LightBar {
    cv::RotatedRect rect;               // 最小外接矩形
    cv::Point2f center;                 // 中心点
    float width;                        // 宽度
    float height;                       // 高度
    float angle;                        // 角度
    std::vector<cv::Point2f> box;       // 四个顶点
};

// 装甲板结构体
struct Armor {
    cv::Point2f center;                 // 中心点
    float width;                        // 宽度
    float height;                       // 高度
    std::vector<LightBar> light_bars;   // 包含的灯条
    std::vector<cv::Point2f> corners;   // 装甲板四个角点
};

class ArmorDetector {
public:
    ArmorDetector();
    ~ArmorDetector();

    // 主检测函数
    std::vector<Armor> detect(const cv::Mat& image, const std::string& color = "blue");

    // 绘制结果
    cv::Mat drawResults(const cv::Mat& image,
        const std::vector<Armor>& armors,
        const std::vector<LightBar>& light_bars);

    // 获取二值化掩膜（调试用）
    cv::Mat getMask() const { return mask_; }

private:
    cv::Mat preprocess(const cv::Mat& image);
    cv::Mat extractColor(const cv::Mat& hsv, const std::string& color);
    std::vector<LightBar> findLightBars(const cv::Mat& mask);
    std::vector<Armor> matchArmors(const std::vector<LightBar>& light_bars);

    // 颜色阈值
    cv::Scalar blue_low_, blue_high_;
    cv::Scalar red_low1_, red_high1_, red_low2_, red_high2_;

    // 灯条参数
    float light_min_area_;
    float light_max_ratio_;
    float light_min_ratio_;

    // 装甲板匹配参数
    float armor_min_ratio_;
    float armor_max_ratio_;
    float max_height_diff_;
    float max_angle_diff_;

    cv::Mat mask_;
};
