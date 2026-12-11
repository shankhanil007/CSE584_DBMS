#pragma once
#include <stdint.h>

constexpr uint64_t EXPECTED_NUM_ROWS = 6001215ULL;
constexpr unsigned long long EXPECTED_Q6_REVENUE = 1231410782283ULL;

constexpr int BW_SD = 12;
constexpr int BASE_SD = 8036;
constexpr uint32_t SD_ENC_LO = 730U;
constexpr uint32_t SD_ENC_HI = 1094U;

constexpr int BW_DC = 4;
constexpr int BASE_DC = 0;
constexpr uint32_t DC_ENC_LO = 5U;
constexpr uint32_t DC_ENC_HI = 7U;

constexpr int BW_QT = 6;
constexpr int BASE_QT = 1;
constexpr uint32_t QT_ENC_LO = 0U;
constexpr uint32_t QT_ENC_HI = 22U;

constexpr int BW_EP = 24;
constexpr int BASE_EP = 90100;
