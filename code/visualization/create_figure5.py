#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hayakawa風入力パターンシミュレーション - 側抑制拡張版
既存のStage 1a/1bのTMパラメータ + GABA_A抑制

Phase 1: 側抑制なし（ベースライン）- 前回の結果
Phase 2: 側抑制あり（生理的条件）
Phase 3: 比較解析
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from datetime import datetime
from typing import Dict, List, Tuple
import os

# =====================================================
# 1. Tsodyks-Markram シナプスモデル
# =====================================================

def tsodyks_markram_irregular(spike_times, tau_rec, tau_facil, U):
    """
    不規則なスパイク時刻列に対するTM応答
    """
    if len(spike_times) == 0:
        return np.array([])
    
    R = 1.0
    u = U
    responses = []
    
    for i, t in enumerate(spike_times):
        response = u * R
        responses.append(response)
        
        R = R - u * R
        u = u + U * (1.0 - u)   # facilitation accumulation (FIX: was buggy `u = u - u`)

        if i < len(spike_times) - 1:
            dt = spike_times[i+1] - t
            R = R + (1 - R) * (1 - np.exp(-dt / tau_rec))
            u = U + (u - U) * np.exp(-dt / tau_facil)   # decay toward U (FIX: was recover-from-zero)
    
    return np.array(responses)


# =====================================================
# 2. 側抑制モデル
# =====================================================

class FeedbackInhibition:
    """
    フィードバック抑制（GABA_A）モデル
    
    興奮性入力に応じて抑制性電流を生成
    """
    
    def __init__(self, tau_rise=2.0, tau_decay=10.0, strength=0.3):
        """
        Parameters:
        -----------
        tau_rise : float
            立ち上がり時定数 [ms]
        tau_decay : float
            減衰時定数 [ms]
        strength : float
            抑制強度（0-1）
        """
        self.tau_rise = tau_rise
        self.tau_decay = tau_decay
        self.strength = strength
        
    def compute_inhibition(self, excitation_times, excitation_amplitudes,
                          duration, dt=0.1):
        """
        興奮性入力から抑制性電流の時系列を計算
        
        Parameters:
        -----------
        excitation_times : array
            興奮性入力のタイミング [ms]
        excitation_amplitudes : array
            興奮性入力の振幅
        duration : float
            シミュレーション時間 [ms]
        dt : float
            時間刻み [ms]
        
        Returns:
        --------
        inhibition : array
            抑制性電流の時系列
        """
        n_steps = int(duration / dt)
        inhibition = np.zeros(n_steps)
        
        for t_exc, amp in zip(excitation_times, excitation_amplitudes):
            # 各興奮性入力に対する抑制応答
            t_array = np.arange(n_steps) * dt
            t_rel = t_array - t_exc
            
            # 双指数関数モデル
            inh_response = np.zeros(n_steps)
            valid = t_rel > 0
            
            if np.any(valid):
                inh_response[valid] = self.strength * amp * (
                    np.exp(-t_rel[valid] / self.tau_decay) -
                    np.exp(-t_rel[valid] / self.tau_rise)
                )
            
            inhibition += inh_response
        
        return inhibition


# =====================================================
# 3. 入力パターン生成（前回と同じ）
# =====================================================

def generate_regular_burst(n_pulses: int, isi: float, ibi: float, 
                          duration: float, noise_cv: float = 0.0,
                          seed: int = None) -> np.ndarray:
    """規則的バースト入力を生成（ノイズあり）"""
    if seed is not None:
        np.random.seed(seed)
    
    spikes = []
    t = 0
    
    while t < duration:
        for i in range(n_pulses):
            if noise_cv > 0:
                jitter = np.random.normal(0, isi * noise_cv)
            else:
                jitter = 0
            
            spike_t = t + i * isi + jitter
            if 0 <= spike_t < duration:
                spikes.append(spike_t)
        
        if noise_cv > 0:
            ibi_jitter = np.random.normal(0, ibi * noise_cv)
        else:
            ibi_jitter = 0
        t += ibi + ibi_jitter
    
    return np.sort(np.array(spikes))


def generate_poisson_spikes(rate: float, duration: float, 
                            seed: int = None) -> np.ndarray:
    """ポアソン過程でスパイク列を生成"""
    if seed is not None:
        np.random.seed(seed)
    
    n_expected = int(rate * duration / 1000 * 2)
    isis = np.random.exponential(1000.0 / rate, n_expected)
    spikes = np.cumsum(isis)
    return spikes[spikes < duration]


# =====================================================
# 4. 統合シミュレーション（側抑制あり/なし）
# =====================================================

def simulate_with_inhibition(
    tm_params: Dict,
    weights: Dict[str, float],
    input_patterns: Dict[str, np.ndarray],
    inhibition: FeedbackInhibition = None,
    n_trials: int = 30,
    noise_cv: float = 0.20,
    duration: float = 5000.0
) -> Tuple[float, float, List[float]]:
    """
    側抑制ありでシミュレーション
    
    Parameters:
    -----------
    tm_params : dict
        TMパラメータ
    weights : dict
        入力重み
    input_patterns : dict
        入力スパイク時刻
    inhibition : FeedbackInhibition or None
        抑制モデル（Noneなら抑制なし）
    n_trials : int
        試行数
    noise_cv : float
        ノイズCV
    duration : float
        シミュレーション時間 [ms]
    
    Returns:
    --------
    mean_response : float
    std_response : float
    trial_responses : list
    """
    trial_responses = []
    
    for trial in range(n_trials):
        seed = trial
        
        # 興奮性応答を計算
        excitation_times = []
        excitation_amps = []
        total_excitation = 0
        
        for source in ['SuM', 'MC', 'Sep']:
            spikes = input_patterns[source]
            
            if len(spikes) == 0:
                continue
            
            # ノイズを追加
            if noise_cv > 0:
                np.random.seed(seed * 100 + hash(source) % 100)
                mean_isi = np.mean(np.diff(spikes)) if len(spikes) > 1 else 100
                jitter = np.random.normal(0, mean_isi * noise_cv, len(spikes))
                noisy_spikes = spikes + jitter
                noisy_spikes = noisy_spikes[noisy_spikes >= 0]
                noisy_spikes = np.sort(noisy_spikes)
            else:
                noisy_spikes = spikes
            
            # TM応答
            tm = tm_params[source]
            responses = tsodyks_markram_irregular(
                noisy_spikes, tm['tau_rec'], tm['tau_facil'], tm['U']
            )
            
            weighted_responses = weights[source] * responses
            total_excitation += np.sum(weighted_responses)
            
            # 抑制計算用に記録
            for t, r in zip(noisy_spikes, weighted_responses):
                excitation_times.append(t)
                excitation_amps.append(r)
        
        # 抑制を計算
        if inhibition is not None:
            excitation_times = np.array(excitation_times)
            excitation_amps = np.array(excitation_amps)
            
            # 時系列抑制を計算
            dt = 1.0
            inh_trace = inhibition.compute_inhibition(
                excitation_times, excitation_amps, duration, dt
            )
            
            # 積分して総抑制量を計算
            total_inhibition = np.sum(inh_trace) * dt / 1000.0  # normalize
        else:
            total_inhibition = 0
        
        # ネット応答 = 興奮 - 抑制
        net_response = max(0, total_excitation - total_inhibition)
        trial_responses.append(net_response)
    
    mean_response = np.mean(trial_responses)
    std_response = np.std(trial_responses)
    
    return mean_response, std_response, trial_responses


# =====================================================
# 5. 拡張実験
# =====================================================

def experiment_burst_with_inhibition(tm_params: Dict, output_dir: str = "."):
    """
    実験: バースト入力 × 側抑制あり/なし
    """
    print("\n" + "="*70)
    print("Extended Experiment: Burst Input with/without Inhibition")
    print("="*70)
    
    # パラメータ
    ibi = 125  # ms (8 Hz)
    duration = 5000  # ms
    n_pulses_range = [1, 2, 3, 4, 5]
    isi_range = [5, 10, 15, 20, 25]  # ms
    
    # 抑制モデル
    inhibition = FeedbackInhibition(tau_rise=2.0, tau_decay=10.0, strength=0.3)
    
    results_no_inh = {}
    results_with_inh = {}
    
    print("\nCondition 1: WITHOUT inhibition (control)")
    print("-" * 70)
    
    for n_pulses in n_pulses_range:
        for isi in isi_range:
            # 入力生成
            burst_spikes = generate_regular_burst(
                n_pulses=n_pulses, isi=isi, ibi=ibi, 
                duration=duration, seed=42
            )
            
            sep_spikes = generate_regular_burst(
                n_pulses=1, isi=100, ibi=100, 
                duration=duration, seed=43
            )
            
            input_patterns = {
                'SuM': burst_spikes,
                'MC': burst_spikes,
                'Sep': sep_spikes
            }
            
            weights = {'SuM': 0.1, 'MC': 0.8, 'Sep': 0.1}
            
            # 抑制なし
            mean_no, std_no, _ = simulate_with_inhibition(
                tm_params, weights, input_patterns, 
                inhibition=None, n_trials=30, noise_cv=0.20, duration=duration
            )
            
            key = f"n{n_pulses}_isi{isi}"
            results_no_inh[key] = {
                'n_pulses': n_pulses,
                'isi': isi,
                'mean_response': mean_no,
                'std_response': std_no
            }
            
            print(f"  n={n_pulses}, ISI={isi:2d}ms: {mean_no:.4f}±{std_no:.4f}")
    
    print("\nCondition 2: WITH inhibition (physiological)")
    print("-" * 70)
    
    for n_pulses in n_pulses_range:
        for isi in isi_range:
            # 同じ入力パターン
            burst_spikes = generate_regular_burst(
                n_pulses=n_pulses, isi=isi, ibi=ibi, 
                duration=duration, seed=42
            )
            
            sep_spikes = generate_regular_burst(
                n_pulses=1, isi=100, ibi=100, 
                duration=duration, seed=43
            )
            
            input_patterns = {
                'SuM': burst_spikes,
                'MC': burst_spikes,
                'Sep': sep_spikes
            }
            
            weights = {'SuM': 0.1, 'MC': 0.8, 'Sep': 0.1}
            
            # 抑制あり
            mean_with, std_with, _ = simulate_with_inhibition(
                tm_params, weights, input_patterns, 
                inhibition=inhibition, n_trials=30, noise_cv=0.20, duration=duration
            )
            
            key = f"n{n_pulses}_isi{isi}"
            results_with_inh[key] = {
                'n_pulses': n_pulses,
                'isi': isi,
                'mean_response': mean_with,
                'std_response': std_with
            }
            
            # 抑制による変化率を計算
            if mean_no > 0:
                change_pct = (mean_with - mean_no) / mean_no * 100
            else:
                change_pct = 0
            
            print(f"  n={n_pulses}, ISI={isi:2d}ms: {mean_with:.4f}±{std_with:.4f} "
                  f"(Δ={change_pct:+.1f}%)")
    
    # 保存
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(output_dir, f"exp_burst_inhibition_{timestamp}.json")
    with open(output_file, 'w') as f:
        json.dump({
            'experiment': 'burst_with_inhibition',
            'parameters': {
                'ibi': ibi,
                'duration': duration,
                'n_pulses_range': n_pulses_range,
                'isi_range': isi_range,
                'inhibition': {
                    'tau_rise': inhibition.tau_rise,
                    'tau_decay': inhibition.tau_decay,
                    'strength': inhibition.strength
                }
            },
            'results_no_inhibition': results_no_inh,
            'results_with_inhibition': results_with_inh,
            'timestamp': timestamp
        }, f, indent=2)
    
    print(f"\n  Results saved: {output_file}")
    
    # プロット
    plot_inhibition_comparison(
        results_no_inh, results_with_inh, 
        n_pulses_range, isi_range, timestamp, output_dir
    )
    
    return results_no_inh, results_with_inh


def experiment_irregular_with_inhibition(tm_params: Dict, output_dir: str = "."):
    """
    実験: 不規則入力 × 側抑制あり/なし
    """
    print("\n" + "="*70)
    print("Extended Experiment: Irregular Input with/without Inhibition")
    print("="*70)
    
    duration = 5000  # ms
    rates = [1, 5, 10, 15, 20]  # Hz
    
    inhibition = FeedbackInhibition(tau_rise=2.0, tau_decay=10.0, strength=0.3)
    
    results_no_inh = {}
    results_with_inh = {}
    
    for rate in rates:
        # 入力生成
        sum_spikes = generate_poisson_spikes(rate, duration, seed=42)
        mc_spikes = generate_poisson_spikes(rate, duration, seed=43)
        sep_spikes = generate_poisson_spikes(rate, duration, seed=44)
        
        input_patterns = {
            'SuM': sum_spikes,
            'MC': mc_spikes,
            'Sep': sep_spikes
        }
        
        # 周波数に応じた重み
        if rate <= 5:
            weights = {'SuM': 0.75, 'MC': 0.0, 'Sep': 0.25}
        elif rate <= 10:
            weights = {'SuM': 0.1, 'MC': 0.8, 'Sep': 0.1}
        else:
            weights = {'SuM': 0.05, 'MC': 0.9, 'Sep': 0.05}
        
        # 抑制なし
        mean_no, std_no, trials_no = simulate_with_inhibition(
            tm_params, weights, input_patterns,
            inhibition=None, n_trials=30, noise_cv=0.20, duration=duration
        )
        
        # 抑制あり
        mean_with, std_with, trials_with = simulate_with_inhibition(
            tm_params, weights, input_patterns,
            inhibition=inhibition, n_trials=30, noise_cv=0.20, duration=duration
        )
        
        results_no_inh[f"{rate}Hz"] = {
            'rate': rate,
            'mean_response': mean_no,
            'std_response': std_no,
            'cv': std_no / mean_no if mean_no > 0 else 0
        }
        
        results_with_inh[f"{rate}Hz"] = {
            'rate': rate,
            'mean_response': mean_with,
            'std_response': std_with,
            'cv': std_with / mean_with if mean_with > 0 else 0
        }
        
        change_pct = (mean_with - mean_no) / mean_no * 100 if mean_no > 0 else 0
        
        print(f"  Rate={rate:2d}Hz:")
        print(f"    No inhibition:   {mean_no:.4f}±{std_no:.4f} (CV={std_no/mean_no if mean_no>0 else 0:.3f})")
        print(f"    With inhibition: {mean_with:.4f}±{std_with:.4f} (CV={std_with/mean_with if mean_with>0 else 0:.3f}) "
              f"(Δ={change_pct:+.1f}%)")
    
    # 保存
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(output_dir, f"exp_irregular_inhibition_{timestamp}.json")
    with open(output_file, 'w') as f:
        json.dump({
            'experiment': 'irregular_with_inhibition',
            'parameters': {
                'duration': duration,
                'rates': rates,
                'inhibition': {
                    'tau_rise': inhibition.tau_rise,
                    'tau_decay': inhibition.tau_decay,
                    'strength': inhibition.strength
                }
            },
            'results_no_inhibition': results_no_inh,
            'results_with_inhibition': results_with_inh,
            'timestamp': timestamp
        }, f, indent=2)
    
    print(f"\n  Results saved: {output_file}")
    
    # プロット
    plot_irregular_inhibition_comparison(
        results_no_inh, results_with_inh, rates, timestamp, output_dir
    )
    
    return results_no_inh, results_with_inh


# =====================================================
# 6. プロット関数
# =====================================================

def plot_inhibition_comparison(results_no, results_with, 
                               n_pulses_range, isi_range,
                               timestamp, output_dir):
    """バースト入力での抑制効果比較"""
    # データを行列に変換
    mean_no = np.zeros((len(n_pulses_range), len(isi_range)))
    mean_with = np.zeros((len(n_pulses_range), len(isi_range)))
    change_pct = np.zeros((len(n_pulses_range), len(isi_range)))
    
    for i, n in enumerate(n_pulses_range):
        for j, isi in enumerate(isi_range):
            key = f"n{n}_isi{isi}"
            mean_no[i, j] = results_no[key]['mean_response']
            mean_with[i, j] = results_with[key]['mean_response']
            if mean_no[i, j] > 0:
                change_pct[i, j] = (mean_with[i, j] - mean_no[i, j]) / mean_no[i, j] * 100
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # カスタムカラーマップ: 白(0) → 青(低) → 赤(高)
    from matplotlib.colors import LinearSegmentedColormap
    colors_main = ['white', 'lightblue', 'blue', 'orange', 'red']
    n_bins = 100
    cmap_main = LinearSegmentedColormap.from_list('custom', colors_main, N=n_bins)
    
    # 変化率用: 青(負) → 白(0) → 赤(正)
    colors_change = ['darkblue', 'blue', 'white', 'red', 'darkred']
    cmap_change = LinearSegmentedColormap.from_list('custom_change', colors_change, N=n_bins)
    
    # No inhibition
    vmax = max(mean_no.max(), mean_with.max())
    im1 = axes[0].imshow(mean_no, aspect='auto', origin='lower', cmap=cmap_main, vmin=0, vmax=vmax)
    axes[0].set_xlabel('ISI [ms]', fontsize=12)
    axes[0].set_ylabel('Number of pulses (n)', fontsize=12)
    axes[0].set_title('WITHOUT Inhibition (Control)', fontsize=14, fontweight='bold')
    axes[0].set_xticks(range(len(isi_range)))
    axes[0].set_xticklabels(isi_range)
    axes[0].set_yticks(range(len(n_pulses_range)))
    axes[0].set_yticklabels(n_pulses_range)
    plt.colorbar(im1, ax=axes[0], label='Response')
    
    # With inhibition
    im2 = axes[1].imshow(mean_with, aspect='auto', origin='lower', cmap=cmap_main, vmin=0, vmax=vmax)
    axes[1].set_xlabel('ISI [ms]', fontsize=12)
    axes[1].set_ylabel('Number of pulses (n)', fontsize=12)
    axes[1].set_title('WITH Inhibition (Physiological)', fontsize=14, fontweight='bold')
    axes[1].set_xticks(range(len(isi_range)))
    axes[1].set_xticklabels(isi_range)
    axes[1].set_yticks(range(len(n_pulses_range)))
    axes[1].set_yticklabels(n_pulses_range)
    plt.colorbar(im2, ax=axes[1], label='Response')
    
    # Change percentage
    vmax_change = max(abs(change_pct.min()), abs(change_pct.max()))
    im3 = axes[2].imshow(change_pct, aspect='auto', origin='lower', 
                        cmap=cmap_change, vmin=-vmax_change, vmax=vmax_change)
    axes[2].set_xlabel('ISI [ms]', fontsize=12)
    axes[2].set_ylabel('Number of pulses (n)', fontsize=12)
    axes[2].set_title('Inhibition Effect (% Change)', fontsize=14, fontweight='bold')
    axes[2].set_xticks(range(len(isi_range)))
    axes[2].set_xticklabels(isi_range)
    axes[2].set_yticks(range(len(n_pulses_range)))
    axes[2].set_yticklabels(n_pulses_range)
    cbar = plt.colorbar(im3, ax=axes[2], label='% Change')
    
    plt.tight_layout()
    output_fig = os.path.join(output_dir, f"burst_inhibition_comparison_{timestamp}.png")
    plt.savefig(output_fig, dpi=300, bbox_inches='tight')
    print(f"  Figure saved: {output_fig}")
    plt.close()


def plot_irregular_inhibition_comparison(results_no, results_with, 
                                        rates, timestamp, output_dir):
    """不規則入力での抑制効果比較"""
    mean_no = [results_no[f"{r}Hz"]['mean_response'] for r in rates]
    std_no = [results_no[f"{r}Hz"]['std_response'] for r in rates]
    cv_no = [results_no[f"{r}Hz"]['cv'] for r in rates]
    
    mean_with = [results_with[f"{r}Hz"]['mean_response'] for r in rates]
    std_with = [results_with[f"{r}Hz"]['std_response'] for r in rates]
    cv_with = [results_with[f"{r}Hz"]['cv'] for r in rates]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # カスタムカラー
    color_no = '#2E86AB'      # 青
    color_with = '#A23B72'    # 紫ピンク
    
    # Mean response comparison
    axes[0].errorbar(rates, mean_no, yerr=std_no, fmt='o-', 
                    label='No inhibition', capsize=5, linewidth=2.5, markersize=9,
                    color=color_no, ecolor=color_no, alpha=0.8)
    axes[0].errorbar(rates, mean_with, yerr=std_with, fmt='s-', 
                    label='With inhibition', capsize=5, linewidth=2.5, markersize=9,
                    color=color_with, ecolor=color_with, alpha=0.8)
    axes[0].set_xlabel('Input Rate [Hz]', fontsize=13)
    axes[0].set_ylabel('Mean Response', fontsize=13)
    axes[0].set_title('Response: Control vs Inhibition', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11, framealpha=0.9)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].tick_params(labelsize=11)
    
    # CV comparison
    axes[1].plot(rates, cv_no, 'o-', label='No inhibition', 
                linewidth=2.5, markersize=9, color=color_no, alpha=0.8)
    axes[1].plot(rates, cv_with, 's-', label='With inhibition', 
                linewidth=2.5, markersize=9, color=color_with, alpha=0.8)
    axes[1].axhline(0.20, color='gray', linestyle='--', linewidth=2, 
                   label='Input CV=0.20', alpha=0.6)
    axes[1].set_xlabel('Input Rate [Hz]', fontsize=13)
    axes[1].set_ylabel('Output CV', fontsize=13)
    axes[1].set_title('Variability: Control vs Inhibition', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11, framealpha=0.9)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].tick_params(labelsize=11)
    
    plt.tight_layout()
    output_fig = os.path.join(output_dir, f"irregular_inhibition_comparison_{timestamp}.png")
    plt.savefig(output_fig, dpi=300, bbox_inches='tight')
    print(f"  Figure saved: {output_fig}")
    plt.close()


# =====================================================
# 7. メイン実行
# =====================================================

def main():
    """メイン実行関数"""
    print("="*70)
    print("Hayakawa-style Simulations - EXTENDED with Inhibition")
    print("Using Stage 1a TM parameters + GABA_A inhibition")
    print("="*70)
    
    # Stage 1a結果を読み込み（複数の場所を試す）
    possible_paths = [
        "/mnt/user-data/uploads/stage1a_results_20251031_131041.json",  # Claude環境
        "stage1a_results_20251031_131041.json",  # カレントディレクトリ
        "./stage1a_results_20251031_131041.json",  # 明示的相対パス
        os.path.expanduser("~/Downloads/stage1a_results_20251031_131041.json"),  # ダウンロードフォルダ
    ]
    
    results_path = None
    for path in possible_paths:
        if os.path.exists(path):
            results_path = path
            break
    
    if results_path is None:
        print("\nERROR: stage1a_results_20251031_131041.json not found!")
        print("Please place this file in one of these locations:")
        for path in possible_paths:
            print(f"  - {path}")
        print("\nOr modify the script to point to the correct location.")
        return
    
    print(f"\nLoading TM parameters from: {results_path}")
    with open(results_path, 'r') as f:
        stage_results = json.load(f)
    
    tm_params = stage_results['tm_parameters']
    
    print("\nLoaded TM Parameters:")
    for source in ['SuM', 'MC', 'Sep']:
        params = tm_params[source]
        print(f"  {source:4s}: tau_rec={params['tau_rec']:7.1f}ms, "
              f"tau_facil={params['tau_facil']:5.1f}ms, U={params['U']:.3f}")
    
    print("\nInhibition Model:")
    print("  Type: Feedback inhibition (GABA_A)")
    print("  tau_rise = 2.0 ms")
    print("  tau_decay = 10.0 ms")
    print("  strength = 0.3 (30% inhibition)")
    
    # 出力ディレクトリ
    output_dir = "hayakawa_simulations"  # カレントディレクトリに作成
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {os.path.abspath(output_dir)}")
    
    # 実験: バースト入力 × 側抑制
    exp_burst_no, exp_burst_with = experiment_burst_with_inhibition(tm_params, output_dir)
    
    # 実験: 不規則入力 × 側抑制
    exp_irr_no, exp_irr_with = experiment_irregular_with_inhibition(tm_params, output_dir)
    
    print("\n" + "="*70)
    print("Extended simulations completed successfully!")
    print(f"Results saved in: {output_dir}")
    print("="*70)
    
    # サマリー
    print("\n### Summary of Inhibition Effects ###")
    print("\nBurst Input (n=3, ISI=10ms):")
    key = "n3_isi10"
    no_val = exp_burst_no[key]['mean_response']
    with_val = exp_burst_with[key]['mean_response']
    print(f"  No inhibition:   {no_val:.4f}")
    print(f"  With inhibition: {with_val:.4f}")
    print(f"  Change: {(with_val-no_val)/no_val*100:+.1f}%")
    
    print("\nIrregular Input (10Hz):")
    no_val = exp_irr_no['10Hz']['mean_response']
    with_val = exp_irr_with['10Hz']['mean_response']
    print(f"  No inhibition:   {no_val:.4f}")
    print(f"  With inhibition: {with_val:.4f}")
    print(f"  Change: {(with_val-no_val)/no_val*100:+.1f}%")


if __name__ == "__main__":
    main()
