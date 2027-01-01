"""
MSM_*.py (58本) および GSM_*.py (17本) から Android PWA 用の
スクリプトカタログ (`docs/catalog.json`) を自動生成するビルドスクリプト。

使い方:
    python cloud/catalog_builder.py
"""

from __future__ import annotations

import json
import pathlib
import re


def classify_script(filename: str) -> dict:
    stem = pathlib.Path(filename).stem
    model = "GSM" if stem.startswith("GSM_") else "MSM"
    body = stem[4:]  # remove MSM_ / GSM_
    if body.endswith("_forecast"):
        body = body[: -len("_forecast")]

    # 地域判定
    region = "全国"
    if "ChubuKanto" in body:
        region = "中部・関東"
        body_core = body.replace("_ChubuKanto", "")
    elif "KinkiChubu" in body:
        region = "近畿・中部"
        body_core = body.replace("_KinkiChubu", "")
    elif "ChugokuShikoku" in body:
        region = "中国・四国"
        body_core = body.replace("_ChugokuShikoku", "")
    elif "_NH" in body:
        region = "北半球"
        body_core = body.replace("_NH", "")
    elif "Point_" in body:
        region = "地点指定"
        body_core = body
    elif "Meridional_" in body:
        region = "経度断面"
        body_core = body
    else:
        body_core = body

    # カテゴリ・必要パラメータ判定
    params: list[str] = []
    if "Snowfall_JPCZ" in body_core:
        category = "JPCZ・降雪"
    elif "Point_CrossSection" in body_core:
        category = "断面図・エマグラム"
        params = ["lat", "lon"]
    elif "Meridional_CrossSection" in body_core:
        category = "断面図・エマグラム"
        params = ["lon"]
    elif "Point_Vorticity_Map" in body_core:
        category = "地点クローズアップ"
        params = ["lat", "lon", "level_hpa"]
    elif "Isentropic_Theta-e" in body_core:
        category = "等温位面・圏界面"
        params = ["theta", "search_dir"]
    elif "Isentropic" in body_core:
        category = "等温位面・圏界面"
        params = ["theta"]
    elif "Dynamic_Tropopause" in body_core:
        category = "等温位面・圏界面"
    elif "Cold_Air_Mass_Flux" in body_core:
        category = "寒気質量フラックス"
        params = ["theta"]
    elif body_core.startswith(("250hPa", "300hPa", "400hPa")):
        category = "上層 (250-400hPa)"
    elif body_core.startswith("500hPa"):
        category = "中層 (500-700hPa)"
    elif body_core.startswith(("850hPa", "925hPa", "VIWVF")):
        category = "下層 (850-925hPa)"
    elif body_core.startswith("Surface"):
        category = "地上要素"
    else:
        category = "その他解析"

    # 日本語の分かりやすいタイトル生成
    title_map = {
        "250hPa_GH_Temp_Wind": "250hPa 高度・気温・風 (ジェット気流)",
        "300hPa_GH_Temp_Wind": "300hPa 高度・気温・風 (ジェット気流)",
        "400hPa_GH_Temp_Wind": "400hPa 高度・気温・風",
        "500hPa_GH_Temp_Wind": "500hPa 高度・気温・風",
        "500hPa_GH_Vort": "500hPa 高度・渦度",
        "500hPa_T_700hPa_T-Td": "500hPa 気温 ＆ 700hPa 湿数 (T-Td)",
        "850hPa_GH_Temp_Wind": "850hPa 高度・気温・風",
        "850hPa_Temp_Wind_700hPa_P-VEL": "850hPa 気温・風 ＆ 700hPa 上昇流 (ω)",
        "850hPa_TFP_Fronts_Wind": "850hPa 前線解析 (TFP)・風",
        "850hPa_Theta-e_Wind": "850hPa 相当温位 (θe)・風",
        "850hPa_WVFlux_Wind": "850hPa 水蒸気フラックス・風",
        "925hPa_TFP_Fronts_Wind": "925hPa 前線解析 (TFP)・風",
        "925hPa_Theta-e_Wind": "925hPa 相当温位 (θe)・風",
        "Cold_Air_Mass_Flux": "寒気質量フラックス解析",
        "Dynamic_Tropopause_PVU2.0": "動力学的圏界面 (2.0 PVU) 解析",
        "Isentropic_PV_Pressure": "等温位面 渦位 (PV)・気圧",
        "Isentropic_SpecHum_Pressure": "等温位面 比湿・気圧",
        "Isentropic_Theta-e_PV_Pressure": "等相当温位面 渦位 (PV)・気圧",
        "Isentropic_Theta-e_SpecHum_Pressure": "等相当温位面 比湿・気圧",
        "Meridional_CrossSection_Temp_Theta-e_Wind": "南北鉛直断面 (気温・相当温位・風)",
        "Meridional_CrossSection_Temp_Theta-e_Wind_UpdraftHatch": "南北鉛直断面 (気温・θe・風・上昇流ハッチ)",
        "Meridional_CrossSection_Temp_Theta_Wind": "南北鉛直断面 (気温・温位・風)",
        "Point_CrossSection_Temp_Theta-e_Wind_Emagram": "地点時系列断面 ＆ エマグラム (標準)",
        "Point_CrossSection_Temp_Theta-e_Wind_PVU_Emagram": "地点時系列断面 ＆ エマグラム (渦位PVU)",
        "Point_CrossSection_Temp_Theta-e_Wind_RH_Emagram": "地点時系列断面 ＆ エマグラム (相対湿度RH)",
        "Point_CrossSection_Temp_Theta-e_Wind_UpdraftHatch_Emagram": "地点時系列断面 ＆ エマグラム (上昇流)",
        "Point_CrossSection_Temp_Theta-e_Wind_Vort_Emagram": "地点時系列断面 ＆ エマグラム (渦度)",
        "Point_Vorticity_Map": "地点中心 渦度・高度クローズアップ図",
        "Snowfall_JPCZ": "JPCZ・降雪・地上Tw・上空寒気 2パネル解析",
        "Surface_MixRatio_Wind": "地上 混合比・風",
        "Surface_Precip_Wind": "地上 降水量・風",
        "Surface_PWAT_Wind": "可降水量 (PWAT)・地上風",
        "Surface_Temp_Wind": "地上 気温・風",
        "Surface_Theta-e_Wind": "地上 相当温位 (θe)・風",
        "Surface_Theta_Wind": "地上 温位 (θ)・風",
        "VIWVF": "鉛直積算水蒸気フラックス (VIWVF)",
    }

    readable = title_map.get(body_core)
    if not readable:
        readable = body_core.replace("_", " ")

    valid_utc = [0, 6, 12, 18] if model == "GSM" else [0, 3, 6, 9, 12, 15, 18, 21]
    default_max_ft = 264 if model == "GSM" else 78

    # 検索キーワード
    search_text = f"{filename} {model} {region} {category} {readable}".lower()

    return {
        "filename": filename,
        "id": stem,
        "model": model,
        "region": region,
        "category": category,
        "title": f"[{region}] {readable}" if region not in ("全国", "地点指定", "経度断面") else readable,
        "short_title": readable,
        "params": params,
        "valid_utc_hours": valid_utc,
        "default_max_ft": default_max_ft,
        "search_text": search_text,
    }


DEFAULT_PRESETS = [
    {
        "id": "preset_jpcz_winter",
        "name": "❄️ 冬型・JPCZ監視セット",
        "description": "JPCZ降雪2パネル(全国) ＋ MSM 850hPa相当温位 ＋ MSM 500hPa高度・気温",
        "scripts": [
            "MSM_Snowfall_JPCZ_forecast.py",
            "MSM_850hPa_Theta-e_Wind_forecast.py",
            "MSM_500hPa_GH_Temp_Wind_forecast.py",
        ],
    },
    {
        "id": "preset_heavy_rain",
        "name": "🌧️ 大雨・水蒸気流入セット",
        "description": "鉛直積算水蒸気フラックス(VIWVF) ＋ 850hPa相当温位 ＋ 地上降水・風",
        "scripts": [
            "MSM_VIWVF_forecast.py",
            "MSM_850hPa_Theta-e_Wind_forecast.py",
            "MSM_Surface_Precip_Wind_forecast.py",
        ],
    },
    {
        "id": "preset_synoptic_gsm",
        "name": "🌏 GSM 総観場セット (長期)",
        "description": "GSM 300hPaジェット ＋ 500hPa高度・渦度 ＋ 850hPa気温・上昇流 ＋ 地上降水",
        "scripts": [
            "GSM_300hPa_GH_Temp_Wind_forecast.py",
            "GSM_500hPa_GH_Vort_forecast.py",
            "GSM_850hPa_Temp_Wind_700hPa_P-VEL_forecast.py",
            "GSM_Surface_Precip_Wind_forecast.py",
        ],
    },
    {
        "id": "preset_point_emagram",
        "name": "📍 地点断面＆エマグラム",
        "description": "指定地点の時系列鉛直断面＆エマグラム (標準 ＋ 相対湿度RH)",
        "scripts": [
            "MSM_Point_CrossSection_Temp_Theta-e_Wind_Emagram_forecast.py",
            "MSM_Point_CrossSection_Temp_Theta-e_Wind_RH_Emagram_forecast.py",
        ],
    },
]


CITY_PRESETS = [
    {"name": "デフォルト (明石/標準 35.0N, 135.0E)", "lat": "", "lon": ""},
    {"name": "札幌 (43.06N, 141.35E)", "lat": "43.06", "lon": "141.35"},
    {"name": "青森 (40.82N, 140.74E)", "lat": "40.82", "lon": "140.74"},
    {"name": "仙台 (38.27N, 140.87E)", "lat": "38.27", "lon": "140.87"},
    {"name": "新潟 (37.91N, 139.02E)", "lat": "37.91", "lon": "139.02"},
    {"name": "金沢 (36.56N, 136.66E)", "lat": "36.56", "lon": "136.66"},
    {"name": "福井 (36.06N, 136.22E)", "lat": "36.06", "lon": "136.22"},
    {"name": "長野 (36.65N, 138.18E)", "lat": "36.65", "lon": "138.18"},
    {"name": "東京 (35.69N, 139.69E)", "lat": "35.69", "lon": "139.69"},
    {"name": "名古屋 (35.17N, 136.91E)", "lat": "35.17", "lon": "136.91"},
    {"name": "京都 (35.01N, 135.77E)", "lat": "35.01", "lon": "135.77"},
    {"name": "大阪 (34.69N, 135.50E)", "lat": "34.69", "lon": "135.50"},
    {"name": "米子・松江 (35.47N, 133.05E)", "lat": "35.47", "lon": "133.05"},
    {"name": "広島 (34.40N, 132.46E)", "lat": "34.40", "lon": "132.46"},
    {"name": "高知 (33.56N, 133.53E)", "lat": "33.56", "lon": "133.53"},
    {"name": "福岡 (33.59N, 130.40E)", "lat": "33.59", "lon": "130.40"},
    {"name": "鹿児島 (31.56N, 130.56E)", "lat": "31.56", "lon": "130.56"},
    {"name": "那覇 (26.21N, 127.68E)", "lat": "26.21", "lon": "127.68"},
]


def build_catalog(root_dir: pathlib.Path) -> dict:
    msm_files = sorted(p.name for p in root_dir.glob("MSM_*.py") if p.is_file())
    gsm_files = sorted(p.name for p in root_dir.glob("GSM_*.py") if p.is_file())

    scripts = [classify_script(fn) for fn in (msm_files + gsm_files)]
    categories = []
    for item in scripts:
        if item["category"] not in categories:
            categories.append(item["category"])

    valid_names = {s["filename"] for s in scripts}
    presets = [
        {
            **pr,
            "scripts": [s for s in pr["scripts"] if s in valid_names],
        }
        for pr in DEFAULT_PRESETS
    ]

    return {
        "version": 1,
        "total_count": len(scripts),
        "msm_count": len(msm_files),
        "gsm_count": len(gsm_files),
        "categories": categories,
        "presets": presets,
        "cities": CITY_PRESETS,
        "scripts": scripts,
    }


def main() -> None:
    root_dir = pathlib.Path(__file__).resolve().parent.parent
    out_path = root_dir / "docs" / "catalog.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    catalog = build_catalog(root_dir)
    out_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Built catalog: {out_path} "
        f"(Total={catalog['total_count']}, MSM={catalog['msm_count']}, GSM={catalog['gsm_count']})"
    )


if __name__ == "__main__":
    main()
