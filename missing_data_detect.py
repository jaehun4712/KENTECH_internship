import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import quad

# ----------------------------
# 파일 경로
# ----------------------------
bms_file = r"C:\Users\OWNER\Desktop\EV6_2301\3week_data\bms_01241225206_2023-08.csv"
ocv_file = r"C:\Users\OWNER\Desktop\EV6_2301\NE_Cell_Characterization_performance.xlsx"

# ----------------------------
# BMS 데이터 로드 및 시간 처리
# ----------------------------
bms_df = pd.read_csv(bms_file)
bms_df['time'] = pd.to_datetime(bms_df['time'], format='mixed', errors='coerce')
bms_df = bms_df.sort_values('time').reset_index(drop=True)

# delta_sec 계산 및 segment 구분
bms_df['delta_sec_raw'] = bms_df['time'].diff().dt.total_seconds().fillna(0)
gap_indices = bms_df.index[bms_df['delta_sec_raw'] > 60].tolist()#시간간격이 60초보다 크면 bms꺼짐 or 날짜변경으로
                                                                   #판단하여 단절지점 분류

segment_id = 0
segments = []
for i in range(len(bms_df)):
    segments.append(segment_id)
    if i in gap_indices:
        segment_id += 1
bms_df['segment_id'] = segments

# 각 세그먼트에서 다시 delta_sec 계산
bms_df['delta_sec'] = (
    bms_df.groupby('segment_id')['time']#그룹화한 segment_id내에서 시간간격 계산
    .diff()
    .dt.total_seconds() #시간간격을 초단위로 변경
    .fillna(0)
)

# delta_sec > 10 제거용 마스크
bms_df['valid'] = bms_df['delta_sec'] <= 10

# ----------------------------
# OCV 곡선 처리
# ----------------------------
ocv_raw = pd.read_excel(ocv_file, sheet_name='SOC-OCV')
start_row = ocv_raw[ocv_raw.iloc[:, 6] == 'SOC (%)'].index[0] + 1
soc_ocv_data = ocv_raw.iloc[start_row:, [6, 9]] #C_rate=0.05C로 수정
soc_ocv_data.columns = ['SOC', 'OCV']
soc_ocv_data = soc_ocv_data.dropna().astype(float)

soc_vals = soc_ocv_data['SOC'].values/100
ocv_vals = soc_ocv_data['OCV'].values

valid_mask = (~np.isnan(soc_vals)) & (~np.isnan(ocv_vals))
soc_vals = soc_vals[valid_mask]
ocv_vals = ocv_vals[valid_mask]

sort_idx = np.argsort(soc_vals)
soc_vals = soc_vals[sort_idx]
ocv_vals = ocv_vals[sort_idx]

ocv_func = interp1d(soc_vals, ocv_vals, kind='linear', fill_value="extrapolate")

# ----------------------------
# SOC 기반 에너지 계산
# ----------------------------
Qmax = 56.47

bms_columns = [col.lower() for col in bms_df.columns]
soc_col = next((col for col in bms_columns if 'soc' in col), None)

if soc_col:
    soc_series = bms_df.loc[bms_df['valid'], bms_df.columns[bms_columns.index(soc_col)]].dropna()
    soc_0 = soc_series.iloc[0]/100
    soc_1 = soc_series.iloc[-1]/100


    def compute_estored(soc):
        # 벡터나 배열일 경우
        if isinstance(soc, (np.ndarray, list, pd.Series)):
            soc = np.clip(soc, 0.001, 0.999)
            return np.array([compute_estored(s) for s in soc])

        # 단일 값일 경우
        if soc <= 0.001:
            return 0
        try:
            result, _ = quad(ocv_func, 0, soc, limit=1000, epsabs=1e-6, epsrel=1e-6)
            return Qmax * result*192*2
        except Exception as e:
            print(f"[적분 실패] SOC: {soc:.4f} → 오류: {e}")
            return 0


    e_stored_0 = compute_estored(soc_0)
    e_stored_1 = compute_estored(soc_1)
    e_stored_diff = e_stored_0 - e_stored_1

    print(f"SOC_0: {soc_0 * 100:.1f}%, E_stored_0: {e_stored_0:.2f} Wh")
    print(f"SOC_1: {soc_1 * 100:.1f}%, E_stored_1: {e_stored_1:.2f} Wh")
    print(f"E_stored_0 - E_stored_1: {e_stored_diff:.2f} Wh")
else:
    print("⚠️ SOC 컬럼을 찾을 수 없습니다.")
    exit()

# ----------------------------
# 조건별 에너지 계산
# ----------------------------
df = bms_df.copy()
df.columns = [col.lower() for col in df.columns]

cable_col = 'chrg_cable_conn'
speed_col = 'speed'
current_col = 'pack_current'
voltage_col = 'pack_volt'
time_interval = 'delta_sec'

def calc_energy(voltage, current, time_s):
    return (voltage * current * time_s) / 3600

# 조건 정의 (모두 valid 구간만 포함)
cond_discharge_drive = df['valid'] & (df[cable_col] == 0) & (df[speed_col] > 0) & (df[current_col] > 0)
cond_discharge_idle  = df['valid'] & (df[cable_col] == 0) & (df[speed_col] == 0) & (df[current_col] > 0)
cond_trip_charge     = df['valid'] & (df[cable_col] == 0) &(df[current_col] < 0)
cond_charging        = df['valid'] & (df[cable_col] == 1) & (df[speed_col] == 0) & (df[current_col] < 0)
cond_charging_idle   = df['valid'] & (df[cable_col] == 1) & (df[speed_col] == 0) & (df[current_col] > 0)


import matplotlib.pyplot as plt
import numpy as np
# 조건별 마스크 계산
cond1 = (df[cable_col] == 0) & (df[speed_col] > 0) & (df[current_col] > 0)#(1)주행만
cond2 = (df[cable_col] == 0) & (df[speed_col] > 0) & (df[current_col] < 0)#(2)주행 중 회생제동
cond3 = (df[cable_col] == 0) & (df[speed_col] == 0) & (df[current_col] > 0)#(3)정지+충전기x+대기전력소모
cond4 = (df[cable_col] == 1) & (df[speed_col] == 0) & (df[current_col] < 0)#(4)정지+충전기o
cond5 = (df[cable_col] == 1) & (df[speed_col] == 0) & (df[current_col] > 0)#(5)정지+충전기o+대기전력소모


cond6 = (df[cable_col] == 0) & (df[speed_col] == 0) & (df[current_col] == 0)#가능) 완전한 정지상태. 충전기x, speed=0, current=0
cond7 = (df[cable_col] == 1) & (df[speed_col] == 0) & (df[current_col] == 0)#가능) 완전한 정지상태. 충전기연결, speed=0, current=0

cond8 = (df[cable_col] == 0) & (df[speed_col] == 0) & (df[current_col] <0)# 왜나오지.?? 충전기 없이 speed=0이지만 current가 음수인경우
cond9 = (df[cable_col] == 0) & (df[speed_col] > 0) & (df[current_col] == 0)# 왜나오지..?? 충전기 없이 speed있지만 current 없는 경우


#cond10 = (df[cable_col] == 1) & (df[speed_col] > 0)  # 이론상 불가능+bms에도 존재 안하는부분

combined = cond1 | cond2 | cond3 | cond4 | cond5| cond6| cond7 |cond8| cond9
# 7가지상황+ㅈmissing상황의 합집합. missing data가 더 있는지 추가점검

# 빠진 구간 마스크
missing = ~combined
#plt.figure(figsize=(15,3))
#plt.plot(missing.index, missing.astype(int), label='Missing data (Not in 9 parts)', color='green')
#plt.plot(cond1.index, cond1.astype(int), label='Discharge Drive', alpha=0.7)
#plt.plot(cond2.index, cond2.astype(int), label='Charge Regen', alpha=0.7)
#plt.plot(cond3.index, cond3.astype(int), label='Discharge Idle', alpha=0.7)
#plt.plot(cond4.index, cond4.astype(int), label='Real Charging', alpha=0.7)
#plt.plot(cond5.index, cond5.astype(int), label='Charging Idle', alpha=0.7)
#plt.plot(cond6.index, cond6.astype(int), label='0 0 0', alpha=0.7, color='black')
#plt.plot(cond7.index, cond7.astype(int), label='1 0 0', alpha=0.7, color='black')
#plt.plot(cond8.index, cond8.astype(int), label='0 0 -', color='blue')
#plt.plot(cond9.index, cond9.astype(int), label='0 + 0', color='yellow')


#plt.plot(cond10.index, cond10.astype(int), label='cable=1, speed + ', color='gray')

plt.yticks([0,1])
plt.xlabel('Index or Time')
plt.title('Condition Coverage Over Time')
plt.legend(loc='upper right')
plt.show()

import matplotlib.pyplot as plt
import matplotlib
from matplotlib import rc

# 한글 폰트 설정 (Windows의 경우)
matplotlib.rcParams['font.family'] = 'Malgun Gothic'  # 맑은 고딕
matplotlib.rcParams['axes.unicode_minus'] = False     # 음수 기호 깨짐 방지

from datetime import timedelta
import matplotlib.pyplot as plt

# cond2가 True인 인덱스 리스트 (int)
cond2_idx = df[cond2].index.tolist()

followed_by_cond8 = []
window_size = 1  # 몇 행 이내 확인할지

for t in cond2_idx:
    # 인덱스 범위 벗어나면 종료
    if t + window_size >= len(df):
        continue
    # t부터 t+window_size 범위 내에 cond8 발생 여부 확인
    if cond8.iloc[t : t + window_size + 1].any():
        followed_by_cond8.append(t)

# 시각화 (기존과 동일)
plt.figure(figsize=(15, 4))
plt.plot(df.index, cond2.astype(int), label='cond2 (회생제동)', alpha=0.7)
plt.plot(df.index, cond8.astype(int), label='cond8 (잔여 회생)', alpha=0.7)
plt.scatter(followed_by_cond8, [1.1]*len(followed_by_cond8), color='red', label='cond2 → cond8', s=15)

plt.yticks([0, 1])
plt.legend()
plt.title("cond2 이후 cond8 발생 시점 (인덱스 기준)")
plt.show()

import matplotlib.pyplot as plt

plt.figure(figsize=(15, 4))
plt.plot(df.index, cond2.astype(int), label='cond2', alpha=0.7)
plt.plot(df.index, cond8.astype(int), label='cond8', alpha=0.7)

for t in followed_by_cond8:
    # cond2 위치 t에서 가장 가까운 cond8 위치 찾기
    next_cond8_idx = cond8.iloc[t : t + window_size + 1].idxmax()
    plt.annotate('', xy=(next_cond8_idx, 1.05), xytext=(t, 1.05),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1))

plt.yticks([0, 1])
plt.legend()
plt.title("cond2 발생 후 cond8까지 화살표 연결")
plt.show()

import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(15, 3))

# cond2 구간(발생 시점부터 다음 발생 전까지 혹은 window_size 기간)을 1로 표시
cond2_pos = np.where(cond2)[0]
cond8_pos = np.where(cond8)[0]

plt.bar(cond2_pos, np.ones_like(cond2_pos), width=1, color='blue', alpha=0.5, label='cond2 (회생제동)')
plt.bar(cond8_pos, np.ones_like(cond8_pos)*0.5, width=1, color='green', alpha=0.5, label='cond8 (잔여 회생)')

plt.yticks([0.5, 1], ['cond8', 'cond2'])
plt.legend()
plt.title("계단형 막대 그래프로 cond2와 cond8 위치 표시")
plt.show()



import matplotlib.pyplot as plt

time_diffs = []

window_size = 30  # 예시와 동일하게 5행 이내로 본다고 가정

for t in followed_by_cond8:
    cond8_window = cond8.iloc[t : t + window_size + 1]
    if cond8_window.any():
        first_cond8_idx = cond8_window.idxmax()
        diff = first_cond8_idx - t
        time_diffs.append(diff)

plt.figure(figsize=(8,4))
plt.hist(time_diffs, bins=range(0, window_size+2), align='left', rwidth=0.8, color='purple')
plt.xlabel('cond2 이후 cond8 발생까지 인덱스 간격 (행)')
plt.ylabel('빈도')
plt.title('cond2 발생 후 cond8까지 걸린 시간 분포')
plt.show()


import matplotlib.pyplot as plt

plt.figure(figsize=(15, 4))
plt.plot(df.index, cond2.astype(int), label='cond2', alpha=0.7)
plt.plot(df.index, cond8.astype(int), label='cond8', alpha=0.7)

for t in followed_by_cond8:
    # cond2 위치 t에서 가장 가까운 cond8 위치 찾기
    cond8_window = cond8.iloc[t : t + window_size + 1]
    if cond8_window.any():
        next_cond8_idx = cond8_window.idxmax()
        plt.plot([t, next_cond8_idx], [1, 1], 'r-', lw=1)  # 두 점을 빨간 선으로 연결
        plt.scatter([t, next_cond8_idx], [1, 1], color='red', s=20)  # 점 표시

plt.yticks([0, 1])
plt.legend()
plt.title("cond2 발생 시점과 cond8 발생 시점 연결")
plt.show()

#####################################################
ratio = len(followed_by_cond8) / len(cond2_idx)
print(f"cond2 발생 후 cond8이 따라온 비율: {ratio:.2%}")

cond8_only = cond8 & (~cond2)
print(f"cond2 없이 cond8만 발생한 시점 수: {cond8_only.sum()}")


false_cases = []
window_back = 1
for i in cond8[cond8].index:
    if not cond2.iloc[max(0, i - window_back):i].any():
        false_cases.append(i)
print(f"cond8 발생 시점 중 cond2가 직전 {window_back}행에 없던 경우 수: {len(false_cases)}")

# cond8이 True인 인덱스 리스트
cond8_idx = df[cond8].index.tolist()

cond8_preceded_by_cond2 = []  # cond2가 5행 이내에 있었던 경우만 저장

for t in cond8_idx:
    start = max(0, t - 1)  # 앞쪽 경계 고려
    if cond2.iloc[start : t].any():  # 직전 5행에 cond2가 있는지 확인
        cond8_preceded_by_cond2.append(t)

# 비율 계산
total_cond8 = len(cond8_idx)
valid_cond8 = len(cond8_preceded_by_cond2)
percent = valid_cond8 / total_cond8 * 100 if total_cond8 > 0 else 0

print(f"cond8 발생 시점 중 cond2가 직전 1행에 있었던 비율: {percent:.2f}%")
print(f"cond8만 단독으로 발생한 경우 수: {total_cond8 - valid_cond8}")

plt.figure(figsize=(15, 4))
plt.plot(df.index, cond2.astype(int), label='cond2 (회생제동)', alpha=0.7)
plt.plot(df.index, cond8.astype(int), label='cond8 (잔여 회생)', alpha=0.7)
plt.scatter(cond8_preceded_by_cond2, [1.1]*len(cond8_preceded_by_cond2), color='red', label='cond8←cond2 (1행 내)', s=15)

plt.yticks([0, 1])
plt.legend()
plt.title("cond8 발생 시점 직전 1행 내 cond2 유무 확인")
plt.show()




ratios = []
for w in range(1, 11):
    followed_by_cond8 = []
    for t in cond2_idx:
        if t + w >= len(df):
            continue
        if cond8.iloc[t+1 : t + w + 1].any():  # t+1부터 w개
            followed_by_cond8.append(t)
    ratio = len(followed_by_cond8) / len(cond2_idx) * 100
    ratios.append(ratio)

plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), ratios, marker='o')
plt.xlabel('window size (행 수)')
plt.ylabel('cond2 → cond8 비율 (%)')
plt.title('cond2 이후 cond8 발생 비율 (window_size별)')
plt.grid(True)
plt.show()



offsets = []

for i in cond8[cond8].index:
    for offset in range(1, 10):  # 1행부터 5행 전까지 검색
        if i - offset < 0:
            continue
        if cond2.iloc[i - offset]:
            offsets.append(offset)
            break
    else:
        offsets.append(None)  # cond2가 5행 이내에 없던 경우

# 막대그래프
from collections import Counter
counts = Counter(offsets)

plt.figure(figsize=(7,4))
labels = [f"{k}행 전" if k else "없음" for k in counts.keys()]
plt.bar(labels, counts.values())
plt.title("cond8 발생 시 cond2가 몇 행 전에 있었는가")
plt.ylabel("횟수")
plt.show()



import matplotlib.pyplot as plt

# cond2 발생 인덱스 리스트
cond2_idx = df[cond2].index.tolist()

# 각 cond2 발생 후 cond8이 나타나는 최소 거리(행 단위)를 저장할 리스트
distances = []

window_max = 20  # 최대 몇 행 이내까지 찾을지 (예: 20행 = 40초)

for t in cond2_idx:
    # t 이후 최대 window_max행까지 cond8 탐색
    found = False
    for offset in range(1, window_max + 1):
        if t + offset >= len(df):
            break
        if cond8.iloc[t + offset]:
            distances.append(offset)
            found = True
            break
    if not found:
        # cond8이 window_max행 이내에 없으면 None 또는 큰 수로 처리 가능
        distances.append(None)

# None 값을 제외한 거리 리스트
filtered_distances = [d for d in distances if d is not None]

# 분포 시각화
plt.figure(figsize=(10,5))
plt.hist(filtered_distances, bins=range(1, window_max+2), align='left', rwidth=0.8)
plt.xticks(range(1, window_max+1))
plt.xlabel('cond2 발생 후 cond8까지 거리(행 단위)')
plt.ylabel('빈도수')
plt.title(f'회생제동(cond2) 후 잔여회생제동(cond8)까지 거리 분포 (최대 {window_max}행 이내)')
plt.show()


total_cond8_follow = len(filtered_distances)
within_1 = sum(d == 1 for d in filtered_distances)
max_distance = max(filtered_distances) if filtered_distances else None

print(f"잔여회생제동(cond8)이 cond2 발생 후 나타난 횟수: {total_cond8_follow}")
print(f"그 중 1행 이내에 발생한 비율: {within_1 / total_cond8_follow * 100:.2f}%")
print(f"최대 발생 거리(행 단위): {max_distance}")


cond8_idx = df[cond8].index.tolist()

# cond8 발생 시점에서 직전 cond2 발생 거리(몇 행 전인지)를 저장할 리스트
distances_back = []

for t in cond8_idx:
    found = False
    for offset in range(1, window_max + 1):
        if t - offset < 0:
            break
        if cond2.iloc[t - offset]:
            distances_back.append(offset)
            found = True
            break
    if not found:
        distances_back.append(None)

filtered_distances_back = [d for d in distances_back if d is not None]

plt.figure(figsize=(10,5))
plt.hist(filtered_distances_back, bins=range(1, window_max+2), align='left', rwidth=0.8, color='orange')
plt.xticks(range(1, window_max+1))
plt.xlabel('cond8 발생 전 cond2까지 거리(행 단위)')
plt.ylabel('빈도수')
plt.title(f'잔여회생제동(cond8) 발생 전 회생제동(cond2)까지 거리 분포 (최대 {window_max}행 이내)')
plt.show()


import matplotlib.pyplot as plt

# cond2, cond8 발생 인덱스 리스트
cond2_idx = df[cond2].index.tolist()
cond8_idx = df[cond8].index.tolist()

# cond8 각 발생 시점에서 가장 가까운 cond2 발생 시점 찾기 (작거나 같은 행 중 가장 큰 값)
diff_list = []

for c8 in cond8_idx:
    # cond2 중 c8보다 작거나 같은 인덱스 중 가장 큰 값
    prev_cond2 = max([x for x in cond2_idx if x <= c8], default=None)
    if prev_cond2 is not None:
        diff = c8 - prev_cond2
        diff_list.append(diff)

plt.figure(figsize=(10, 5))
plt.hist(diff_list, bins=range(0, max(diff_list)+2), align='left', rwidth=0.8)
plt.xlabel('행 번호 차이 (cond8 발생 행 - 직전 cond2 발생 행)')
plt.ylabel('빈도수')
plt.title('cond8 발생 시점과 직전 cond2 발생 시점 간 행 번호 차이 분포')
plt.hist(diff_list, bins=range(0, max(diff_list)+2), align='left', rwidth=0.8)

plt.show()

cond8_prev1_is_cond2 = 0

for c8 in cond8_idx:
    prev_idx = c8 - 1
    if prev_idx in df.index and cond2.loc[prev_idx]:
        cond8_prev1_is_cond2 += 1

print(f"cond8 발생 시점 중 직전 1행에 cond2가 있는 경우: {cond8_prev1_is_cond2} / {len(cond8_idx)}")
print(f"비율: {cond8_prev1_is_cond2 / len(cond8_idx) * 100:.2f}%")

diff_1_count = sum(d == 1 for d in diff_list)
print(f"cond2 발생 후 cond8까지 행 차이가 1인 경우: {diff_1_count} / {len(cond8_idx)}")
print(f"비율: {diff_1_count / len(cond8_idx) * 100:.2f}%")
