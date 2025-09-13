#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Iterable, Dict
import argparse
import sys
import os
import timeit


# ======================
# KMP (Knuth–Morris–Pratt)
# ======================

def _kmp_build_lps(pattern: str) -> List[int]:
    """Будує масив LPS (Longest Proper Prefix which is also Suffix) для KMP."""
    lps = [0] * len(pattern)
    length = 0  # довжина поточного префікса = суфікса
    i = 1
    while i < len(pattern):
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        else:
            if length != 0:
                length = lps[length - 1]
            else:
                lps[i] = 0
                i += 1
    return lps


def kmp_search(text: str, pattern: str) -> List[int]:
    """Пошук усіх входжень шаблону в тексті за алгоритмом KMP."""
    n, m = len(text), len(pattern)
    if m == 0:
        # Визначення: пустий шаблон "знайдено" в кожній позиції (включно з кінцем)
        return list(range(n + 1))
    lps = _kmp_build_lps(pattern)
    res = []
    i = j = 0  # i — для тексту, j — для шаблону
    while i < n:
        if text[i] == pattern[j]:
            i += 1
            j += 1
            if j == m:
                res.append(i - j)
                j = lps[j - 1]  # продовжуємо шукати наступні входження
        else:
            if j != 0:
                j = lps[j - 1]
            else:
                i += 1
    return res


# ======================
# Boyer–Moore (bad character + good suffix)
# ======================

def _bm_build_bad_char_table(pattern: str) -> Dict[str, int]:
    """Таблиця 'останньої появи' символа в шаблоні (bad character heuristic)."""
    table: Dict[str, int] = {}
    for i, ch in enumerate(pattern):
        table[ch] = i  # остання позиція символа в шаблоні
    return table


def _bm_build_good_suffix(pattern: str):
    """
    Будує структури для 'good suffix' зсувів.
    Повертає (suffix, prefix):
      - suffix[k] = індекс початку підрядка в pattern, який збігається з
        суфіксом довжини k (найправіше вирівнювання). Якщо немає — -1.
      - prefix[k] = True, якщо префікс довжини k шаблону збігається з його суфіксом довжини k.
    Алгоритм із класичної реалізації BM з лінійною препроцесингом.
    """
    m = len(pattern)
    suffix = [-1] * m
    prefix = [False] * m
    for i in range(m - 1):  # для кожного префікса pattern[0..i]
        j = i
        k = 0  # довжина поточного збігу з кінця
        while j >= 0 and pattern[j] == pattern[m - 1 - k]:
            j -= 1
            k += 1
            suffix[k] = j + 1  # найправіша позиція початку цього збігу
        if j == -1:
            prefix[k] = True
    return suffix, prefix


def _bm_move_by_good_suffix(j: int, m: int, suffix: List[int], prefix: List[bool]) -> int:
    """
    Повертає величину зсуву за правилом 'гарного суфікса' при невідповідності на позиції j.
    j — індекс у шаблоні, де сталася невідповідність.
    """
    k = m - 1 - j  # довжина вже співпавшого суфікса
    if k <= 0:
        return 0
    # Випадок 1: існує підрядок у середині патерну, що дорівнює цьому суфіксу
    if suffix[k] != -1:
        return j - suffix[k] + 1
    # Випадок 2: знайти такий префікс шаблону, що дорівнює суфіксу тексту
    for r in range(j + 2, m):
        if prefix[m - r]:
            return r
    return m  # якщо нічого не підійшло — зсуваємо на всю довжину шаблону


def boyer_moore_search(text: str, pattern: str) -> List[int]:
    """Пошук усіх входжень шаблону в тексті за алгоритмом Бойера–Мура (BC + GS)."""
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    bad = _bm_build_bad_char_table(pattern)
    suffix, prefix = _bm_build_good_suffix(pattern)

    res: List[int] = []
    i = 0  # позиція вирівнювання шаблону в тексті
    while i <= n - m:
        j = m - 1
        while j >= 0 and text[i + j] == pattern[j]:
            j -= 1
        if j < 0:
            res.append(i)
            i += m  # можливий варіант: i += m - (suffix[1] if m > 1 else 0)
        else:
            # Зсув за 'поганим символом'
            bc_index = bad.get(text[i + j], -1)
            bc_shift = j - bc_index
            if bc_shift < 1:
                bc_shift = 1
            # Зсув за 'гарним суфіксом'
            gs_shift = 0
            if j < m - 1:
                gs_shift = _bm_move_by_good_suffix(j, m, suffix, prefix)
            i += max(bc_shift, gs_shift)
    return res


# ======================
# Rabin–Karp
# ======================

def rabin_karp_search(text: str, pattern: str, base: int = 256, mod: int = 1_000_000_007) -> List[int]:
    """Пошук усіх входжень шаблону в тексті за алгоритмом Рабіна–Карпа з поновлюваним хешем."""
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    if m > n:
        return []

    # Попередні степені для видалення 'старшого' символа
    high = pow(base, m - 1, mod)

    # Початкові хеші
    ph = 0  # хеш патерну
    th = 0  # хеш поточного вікна в тексті
    for i in range(m):
        ph = (ph * base + ord(pattern[i])) % mod
        th = (th * base + ord(text[i])) % mod

    res = []
    for s in range(n - m + 1):  # позиція вікна
        if ph == th:
            # Для уникнення хибних спрацьовувань перевіряємо підрядок безпосередньо
            if text[s:s + m] == pattern:
                res.append(s)
        if s < n - m:
            # Ролінг-хеш: прибираємо text[s], додаємо text[s + m]
            th = (th - ord(text[s]) * high) % mod
            th = (th * base + ord(text[s + m])) % mod
            th %= mod
    return res


# ======================
# Утиліти та CLI
# ======================

@dataclass
class SearchResult:
    algo: str
    positions: List[int]


def read_text_file(path: str, encoding: str = "utf-8") -> str:
    """Зчитує увесь вміст текстового файлу як рядок."""
    with open(path, "r", encoding=encoding, errors="replace") as f:
        return f.read()


def run_searches(text: str, pattern: str, algo: str = "all") -> List[SearchResult]:
    """Запускає вибрані алгоритми та повертає списки позицій."""
    algo = algo.lower()
    results: List[SearchResult] = []

    def add(name: str, positions: Iterable[int]):
        results.append(SearchResult(name, list(positions)))

    if algo in ("bm", "all"):
        add("Boyer–Moore", boyer_moore_search(text, pattern))
    if algo in ("kmp", "all"):
        add("Knuth–Morris–Pratt", kmp_search(text, pattern))
    if algo in ("rk", "rabin-karp", "all"):
        add("Rabin–Karp", rabin_karp_search(text, pattern))
    return results

def compare_algorithms(file1: str, file2: str):
    """Порівнює ефективність алгоритмів пошуку підрядка для двох текстових файлів."""
    texts = [read_text_file(file1), read_text_file(file2)]
    filenames = [file1, file2]

    substrings = [
        ("arr", "qwertyuiop"),
        ("ті", "asdfghjklz"),
    ]
    algos = [
        ("Boyer–Moore", boyer_moore_search),
        ("Knuth–Morris–Pratt", kmp_search),
        ("Rabin–Karp", rabin_karp_search),
    ]

    results = []

    for idx, text in enumerate(texts):
        print(f"\n=== Файл: {filenames[idx]} ===")
        for sub_type, pattern in zip(["Існуючий", "Вигаданий"], substrings[idx]):
            print(f"\nПідрядок ({sub_type}): '{pattern}'")
            timings = []
            for name, func in algos:
                timer = timeit.Timer(lambda: func(text, pattern))
                t = timer.timeit(number=10)
                timings.append((name, t))
                print(f"{name}: {t:.6f} сек (10 запусків)")
            fastest = min(timings, key=lambda x: x[1])
            print(f"Найшвидший алгоритм для '{sub_type}' підрядка: {fastest[0]}")
            results.append((filenames[idx], sub_type, fastest[0], fastest[1]))

    # Загальний підсумок
    print("\n=== Загальний підсумок ===")
    summary = {}
    for _, _, algo, _ in results:
        summary[algo] = summary.get(algo, 0) + 1
    best_overall = max(summary.items(), key=lambda x: x[1])
    print(f"Найшвидший алгоритм у цілому: {best_overall[0]} (виграв у {best_overall[1]} випадках)")
    best_overall = max(summary.items(), key=lambda x: x[1])
    print(f"Найшвидший алгоритм у цілому: {best_overall[0]} (виграв у {best_overall[1]} випадках)")


if __name__ == "__main__":
    compare_algorithms('topic1.txt', 'topic2.txt')