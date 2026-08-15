#include "armor_detector.h"

ArmorDetector::ArmorDetector() {
    // 初始化颜色阈值（HSV）
    blue_low_ = cv::Scalar(100, 80, 80);
    blue_high_ = cv::Scalar(130, 255, 255);

    red_low1_ = cv::Scalar(0, 80, 80);
    red_high1_ = cv::Scalar(10, 255, 255);
    red_low2_ = cv::Scalar(170, 80, 80);
    red_high2_ = cv::Scalar(180, 255, 255);

    // 灯条参数
    light_min_area_ = 100.0f;
    light_max_ratio_ = 0.4f;
    light_min_ratio_ = 0.1f;

    // 装甲板匹配参数
    armor_min_ratio_ = 1.5f;
    armor_max_ratio_ = 5.0f;
    max_height_diff_ = 0.5f;
    max_angle_diff_ = 10.0f;
}

ArmorDetector::~ArmorDetector() {}

cv::Mat ArmorDetector::preprocess(const cv::Mat& image) {
    cv::Mat blurred, hsv;
    cv::GaussianBlur(image, blurred, cv::Size(5, 5), 0);
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);
    return hsv;
}

cv::Mat ArmorDetector::extractColor(const cv::Mat& hsv, const std::string& color) {
    cv::Mat mask;
    if (color == "blue") {
        cv::inRange(hsv, blue_low_, blue_high_, mask);
    }
    else if (color == "red") {
        cv::Mat mask1, mask2;
        cv::inRange(hsv, red_low1_, red_high1_, mask1);
        cv::inRange(hsv, red_low2_, red_high2_, mask2);
        cv::bitwise_or(mask1, mask2, mask);
    }
    else {
        std::cerr << "Unknown color: " << color << std::endl;
        return cv::Mat();
    }

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

    return mask;
}

std::vector<LightBar> ArmorDetector::findLightBars(const cv::Mat& mask) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<LightBar> light_bars;

    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (const auto& contour : contours) {
        cv::RotatedRect rect = cv::minAreaRect(contour);
        float w = rect.size.width;
        float h = rect.size.height;

        if (w * h < light_min_area_) continue;

        if (w > h) std::swap(w, h);

        float ratio = w / h;
        if (ratio < light_min_ratio_ || ratio > light_max_ratio_) continue;

        std::vector<cv::Point2f> box(4);
        rect.points(box.data());

        LightBar bar;
        bar.rect = rect;
        bar.center = rect.center;
        bar.width = w;
        bar.height = h;
        bar.angle = rect.angle;
        bar.box = box;
        light_bars.push_back(bar);
    }
    return light_bars;
}

std::vector<Armor> ArmorDetector::matchArmors(const std::vector<LightBar>& light_bars) {
    std::vector<Armor> armors;

    for (size_t i = 0; i < light_bars.size(); i++) {
        for (size_t j = i + 1; j < light_bars.size(); j++) {
            const LightBar& bar1 = light_bars[i];
            const LightBar& bar2 = light_bars[j];

            float dx = std::abs(bar1.center.x - bar2.center.x);
            float dy = std::abs(bar1.center.y - bar2.center.y);
            float distance = std::sqrt(dx * dx + dy * dy);

            float h_avg = (bar1.height + bar2.height) / 2.0f;
            float h_diff = std::abs(bar1.height - bar2.height);

            float angle_diff = std::abs(bar1.angle - bar2.angle);
            if (angle_diff > 90) angle_diff = 180 - angle_diff;

            if (distance > h_avg * armor_min_ratio_ &&
                distance < h_avg * armor_max_ratio_ &&
                dy < h_avg * 1.5f &&
                h_diff < h_avg * max_height_diff_ &&
                angle_diff < max_angle_diff_) {

                Armor armor;
                armor.center = cv::Point2f((bar1.center.x + bar2.center.x) / 2,
                    (bar1.center.y + bar2.center.y) / 2);
                armor.width = distance;
                armor.height = h_avg;
                armor.light_bars.push_back(bar1);
                armor.light_bars.push_back(bar2);

                float half_w = armor.width / 2;
                float half_h = armor.height / 2;
                armor.corners.push_back(cv::Point2f(armor.center.x - half_w, armor.center.y - half_h));
                armor.corners.push_back(cv::Point2f(armor.center.x + half_w, armor.center.y - half_h));
                armor.corners.push_back(cv::Point2f(armor.center.x + half_w, armor.center.y + half_h));
                armor.corners.push_back(cv::Point2f(armor.center.x - half_w, armor.center.y + half_h));

                armors.push_back(armor);
            }
        }
    }
    return armors;
}

std::vector<Armor> ArmorDetector::detect(const cv::Mat& image, const std::string& color) {
    std::vector<Armor> armors;
    if (image.empty()) return armors;

    cv::Mat hsv = preprocess(image);
    mask_ = extractColor(hsv, color);
    std::vector<LightBar> light_bars = findLightBars(mask_);
    armors = matchArmors(light_bars);

    return armors;
}

cv::Mat ArmorDetector::drawResults(const cv::Mat& image,
    const std::vector<Armor>& armors,
    const std::vector<LightBar>& light_bars) {
    cv::Mat result = image.clone();

    for (const auto& bar : light_bars) {
        std::vector<cv::Point> contour;
        for (const auto& pt : bar.box) {
            contour.push_back(cv::Point(static_cast<int>(pt.x), static_cast<int>(pt.y)));
        }
        std::vector<std::vector<cv::Point>> contours{ contour };
        cv::drawContours(result, contours, 0, cv::Scalar(0, 255, 0), 2);
        cv::circle(result, bar.center, 3, cv::Scalar(0, 255, 0), -1);
    }

    for (const auto& armor : armors) {
        std::vector<cv::Point> contour;
        for (const auto& corner : armor.corners) {
            contour.push_back(cv::Point(static_cast<int>(corner.x), static_cast<int>(corner.y)));
        }
        std::vector<std::vector<cv::Point>> contours{ contour };
        cv::drawContours(result, contours, 0, cv::Scalar(0, 0, 255), 2);
        cv::circle(result, armor.center, 5, cv::Scalar(0, 0, 255), -1);
    }

    return result;
}