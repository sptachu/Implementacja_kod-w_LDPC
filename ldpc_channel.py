"""
Krok 2: Koder, modulacja, kanał AWGN i demodulator.
Plik: ldpc_channel.py
"""

import numpy as np
from dataclasses import dataclass, asdict


@dataclass
class TransmissionRecord:
    """
    Klasa przechowująca pełne informacje o pojedynczym przejściu
    wiadomości przez kanał transmisyjny. Ułatwia późniejszą analizę i debugowanie.
    """
    message: np.ndarray
    codeword: np.ndarray
    modulated: np.ndarray
    received: np.ndarray
    llr: np.ndarray


def encode_message(message, G):
    """
    Koduje wektor wiadomości przy użyciu macierzy generującej G w ciele GF(2).

    Parametry:
    message (numpy.ndarray): Wektor bitów informacyjnych (1 x k).
    G (numpy.ndarray): Macierz generująca (k x n).

    Zwraca:
    numpy.ndarray: Słowo kodowe (1 x n).
    """
    # Mnożenie wektora przez macierz w GF(2)
    codeword = np.dot(message, G) % 2
    return codeword


def bpsk_modulate(codeword):
    """
    Moduluje słowo kodowe używając modulacji BPSK.
    Mapowanie: 0 -> +1, 1 -> -1.

    Parametry:
    codeword (numpy.ndarray): Wektor bitów słowa kodowego.

    Zwraca:
    numpy.ndarray: Wektor zmodulowanych symboli.
    """
    # Wzór 1 - 2*c poprawnie mapuje: dla c=0 mamy +1, dla c=1 mamy -1
    modulated = 1 - 2 * codeword
    return modulated.astype(float)


def awgn_channel(modulated_signal, snr_db, rate):
    """
    Dodaje Biały Szum Gausowski (AWGN) do transmitowanego sygnału.

    Parametry:
    modulated_signal (numpy.ndarray): Zmodulowane symbole.
    snr_db (float): Stosunek energii bitu do gęstości widmowej mocy szumu (E_b/N_0) w decybelach.
    rate (float): Sprawność kodu (R = k / n).

    Zwraca:
    tuple: (odebrany_sygnal, odchylenie_standardowe_szumu_sigma)
    """
    # Przeliczenie SNR z dB na wartość liniową
    snr_linear = 10 ** (snr_db / 10.0)

    # Obliczenie wariancji szumu: sigma^2 = 1 / (2 * R * (E_b/N_0))
    # Przyjmujemy energię symbolu E_s = 1 (bo symbole to +1 i -1)
    sigma_sq = 1 / (2 * rate * snr_linear)
    sigma = np.sqrt(sigma_sq)

    # Generowanie szumu o rozkładzie normalnym N(0, sigma^2)
    noise = np.random.normal(0, sigma, size=modulated_signal.shape)

    # Dodanie szumu do sygnału
    received_signal = modulated_signal + noise

    return received_signal, sigma


def calculate_llr(received_signal, sigma):
    """
    Oblicza wartości Log-Likelihood Ratio (LLR) dla odebranych symboli.
    Przy naszym mapowaniu BPSK (0 -> +1), dodatnie LLR oznacza, że
    bardziej prawdopodobne jest nadanie '0', a ujemne LLR wskazuje na '1'.

    Parametry:
    received_signal (numpy.ndarray): Sygnał odebrany z kanału.
    sigma (float): Odchylenie standardowe szumu w kanale.

    Zwraca:
    numpy.ndarray: Wektor wartości LLR.
    """
    # Dla kanału AWGN i podanego mapowania wzór to: LLR = 2 * y / sigma^2
    llr = (2 * received_signal) / (sigma ** 2)
    return llr


def transmit_through_channel(message, G, snr_db):
    """
    Funkcja pomocnicza integrująca cały przepływ sygnału od nadajnika do odbiornika
    i zapisująca wynik w obiekcie TransmissionRecord.
    """
    k, n = G.shape
    code_rate = k / n

    # 1. Kodowanie
    codeword = encode_message(message, G)

    # 2. Modulacja
    modulated = bpsk_modulate(codeword)

    # 3. Kanał AWGN
    received, sigma = awgn_channel(modulated, snr_db, code_rate)

    # 4. Obliczanie LLR
    llr = calculate_llr(received, sigma)

    # Utworzenie i zwrócenie rejestratora
    record = TransmissionRecord(
        message=message,
        codeword=codeword,
        modulated=modulated,
        received=received,
        llr=llr
    )
    return record


# Blok testowy
if __name__ == "__main__":
    print("--- Testowanie Modułu Kanału Transmisyjnego ---")

    # Na potrzeby testu definiujemy małą losową macierz generującą G (k=4, n=8) w GF(2)
    np.random.seed(42)  # Dla powtarzalności wyników
    k_bits, n_bits = 4, 8
    G_test = np.random.randint(0, 2, (k_bits, n_bits))

    # Generujemy losową wiadomość
    msg_test = np.random.randint(0, 2, k_bits)
    snr_test_db = 2.0

    print(f"Nadawana wiadomość: {msg_test}")
    print(f"Testowy SNR: {snr_test_db} dB")
    print(f"Sprawność kodu (Rate): {k_bits}/{n_bits} = {k_bits / n_bits}\n")

    # Przepuszczamy wiadomość przez symulowany kanał
    record = transmit_through_channel(msg_test, G_test, snr_test_db)

    # Konwersja rejestratora do słownika, żeby łatwo "podejrzeć" wszystkie etapy
    record_dict = asdict(record)

    print("--- Zawartość TransmissionRecord (krok po kroku) ---")
    for key, value in record_dict.items():
        # Używamy np.round dla czytelniejszego wyświetlania liczb zmiennoprzecinkowych
        if key in ['modulated', 'received', 'llr']:
            print(f"{key.capitalize():<10}: {np.round(value, 3)}")
        else:
            print(f"{key.capitalize():<10}: {value}")