# PRODUCTION

import os
import time
import requests
import pandas as pd
import numpy as np
import ccxt
import re
from datetime import datetime
from numba import njit
from dotenv import load_dotenv

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Cargar variables de entorno desde el archivo .env
load_dotenv()

# Desactivar avisos de Pygame
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

# NO PYGAME NO MIXER NO KEYBOARD
# import pygame
# pygame.mixer.init() 

# stop sound key
# import keyboard

# ==============================================================================
# === 1. CONFIGURACIÓN GENERAL =================================================
# ==============================================================================

EXCHANGE_NAME = 'binance'            # 'bybit', 'bingx', 'binance', 'bitunix'
SYMBOL = 'BCH/USDT'                  # Símbolo según exchange

SIGNALS_TIMEFRAME = '15m'             # TF base para color general de Señal GTI y RSI

# --- CONFIGURACIÓN DE MULTI-TIMEFRAME & PERIODOS GTI ---
GTI_TIMEFRAMES = ['1w', '1d', '4h', '1h']   # Timeframes para lectura detallada GTI
GTI_PERIODS = [5, 11, 14, 18, 30]           # Periodos TSI a calcular por TF

# Flechas indicadoras de dirección TSI (Dirección del valor: positivo vs negativo)
GTI_ARROW_UP = ' 🔻'      # Flecha/Icono cuando TSI >= LIMIT_SC
GTI_ARROW_DOWN = '🔼'    # Flecha/Icono cuando TSI < LIMIT_SV

# --- CONFIGURACIÓN DE MACRO Y MICRO TSI 2 ---
MACRO_TIMEFRAMES = ['1M', '1w', '1d']       # TFs para Macro TSI 2
MICRO_TIMEFRAMES = ['4h', '1h', '15m']      # TFs para Micro TSI 2 (SC/SV)

LIMIT_SC = 0.6                       # Umbral Sobrecompra GTI y TSI 2
LIMIT_SV = -0.6                      # Umbral Sobreventa GTI y TSI 2

# ------------------------------------------------------------------------------
# 🎛️ INTERRUPTORES DE MÓDULOS DE NOTIFICACIÓN
# ------------------------------------------------------------------------------
ENABLE_MACRO_NOTIF = True    # Notificar cambios en Macro TSI2? 
ENABLE_MICRO_NOTIF = True    # Notificar cambios en Micro SC/SV TSI2? 
ENABLE_GTI_NOTIF   = True    # Notificar señales GTI?
ENABLE_RSI_NOTIF   = True    # Notificar estado / extremos de RSI?

# 🔄 NOTIFICACIÓN TOTAL PERIÓDICA (Reporte de estado cada X tiempo)
ENABLE_PERIODIC_FULL_NOTIF = True # Envía el reporte completo periódicamente?
PERIODIC_NOTIF_MINUTES     = 1    # Intervalo en minutos para el reporte completo

# ------------------------------------------------------------------------------

SOUND_FILES = {
    'YELLOW': 'sound_yellow.wav',
    'RED':    'sound_red.wav',
    'BLUE':   'sound_blue.wav',
    'GRAY':   'sound_gray.wav'
}

TELEGRAM_BOT_TOKEN = os.getenv("TG_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TG_CHAT_ID")
TELEGRAM_ENABLED = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)

EMAIL_ENABLED = os.getenv("EMAIL_ENABLED", "False").lower() == "true"
EMAIL_SENDER = os.getenv("EMAIL_SENDER")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")
EMAIL_RECEIVER = os.getenv("EMAIL_RECEIVER")

# --- FILTRO DE DIRECCIÓN DE ALERTAS ---
# Opciones: 'SV' (solo sobreventa/largos), 'SC' (solo sobrecompra/cortos), 'BOTH' (ambas)
ALERT_DIRECTION = 'BOTH'

# Variable global de memoria para controlar cambios de estado
LAST_STATE = {
    'gti_color': None,
    'gti_side': None,
    'macro_color': None,
    'micro_states': {},
    'rsi_label': None,
    'last_price': None,
    'last_periodic_sent': 0  # Timestamp del último envío periódico
}

print(f"TG_TOKEN   : {'OK' if TELEGRAM_BOT_TOKEN else '❌ VACIO'}")
print(f"TG_CHAT_ID : {TELEGRAM_CHAT_ID if TELEGRAM_CHAT_ID else '❌ VACIO'}")

# --- CONFIGURACIÓN DE AUDIO PARA PRECIO ---
ENABLE_PRICE_SOUND = True
SOUND_PRICE_UP = "up.mp3"     # Archivo para cuando el precio sube
SOUND_PRICE_DOWN = "down.mp3" # Archivo para cuando el precio baja

# ==============================================================================
# === 2. MOTOR CORE DE CÁLCULO =================================================
# ==============================================================================

@njit
def _pearson_rolling_kernel(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    x = np.arange(period, dtype=np.float64)
    x_mean = np.mean(x)
    x_dev = x - x_mean
    x_var = np.sum(x_dev ** 2)

    for i in range(period - 1, n):
        y = arr[i - period + 1 : i + 1]
        if np.isnan(y).any():
            continue
        y_mean = np.mean(y)
        y_dev = y - y_mean
        y_var = np.sum(y_dev ** 2)

        if y_var == 0:
            out[i] = 0.0
        else:
            cov = np.sum(x_dev * y_dev)
            out[i] = cov / np.sqrt(x_var * y_var)

    return out


def calculate_pearson_tsi(series: pd.Series, period: int) -> pd.Series:
    values = series.to_numpy(dtype=np.float64)
    result = _pearson_rolling_kernel(values, period)
    return pd.Series(result, index=series.index)


def fetch_klines(exchange, symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df
    except Exception as e:
        print(f"❌ Error descargando Klines ({timeframe}): {e}")
        return pd.DataFrame()


# ==============================================================================
# === 3. MÓDULO 1: EVALUADOR Y MULTI-DETALLE DE SEÑALES GTI ====================
# ==============================================================================

def module_gti_signals(df: pd.DataFrame, alert_direction: str = ALERT_DIRECTION) -> dict:
    """Calcula el estado/color principal de la Señal GTI para el TF base (4h)."""
    df_calc = df.copy()
    for p in GTI_PERIODS:
        df_calc[f'tsi{p}'] = calculate_pearson_tsi(df_calc['close'], p)

    bar = df_calc.iloc[-1]
    t5, t11, t14, t18 = bar['tsi5'], bar['tsi11'], bar['tsi14'], bar['tsi18']

    pair_fast_sc = (t5 > LIMIT_SC) and (t11 > LIMIT_SC) if pd.notna(t5) and pd.notna(t11) else False
    pair_fast_sv = (t5 < LIMIT_SV) and (t11 < LIMIT_SV) if pd.notna(t5) and pd.notna(t11) else False

    pair_slow_sc = (t14 > LIMIT_SC) and (t18 > LIMIT_SC) if pd.notna(t14) and pd.notna(t18) else False
    pair_slow_sv = (t14 < LIMIT_SV) and (t18 < LIMIT_SV) if pd.notna(t14) and pd.notna(t18) else False

    color, side, emoji = 'GRAY', 'NEUTRO', '⚪'

    if (pair_fast_sc and pair_slow_sc) or (pair_fast_sv and pair_slow_sv):
        detected_side = 'SOBRECOMPRA' if pair_fast_sc else 'SOBREVENTA'
        if alert_direction == 'BOTH' or (alert_direction == 'SV' and detected_side == 'SOBREVENTA') or (alert_direction == 'SC' and detected_side == 'SOBRECOMPRA'):
            color, emoji, side = 'YELLOW', '🟡', detected_side

    elif pair_slow_sc or pair_slow_sv:
        detected_side = 'SOBRECOMPRA' if pair_slow_sc else 'SOBREVENTA'
        if alert_direction == 'BOTH' or (alert_direction == 'SV' and detected_side == 'SOBREVENTA') or (alert_direction == 'SC' and detected_side == 'SOBRECOMPRA'):
            color, emoji, side = 'RED', '🔴', detected_side

    elif pair_fast_sc or pair_fast_sv:
        detected_side = 'SOBRECOMPRA' if pair_fast_sc else 'SOBREVENTA'
        if alert_direction == 'BOTH' or (alert_direction == 'SV' and detected_side == 'SOBREVENTA') or (alert_direction == 'SC' and detected_side == 'SOBRECOMPRA'):
            color, emoji, side = 'BLUE', '🔵', detected_side

    return {
        'color': color, 'side': side, 'emoji': emoji,
        't5': t5, 't11': t11, 't14': t14, 't18': t18,
        'price': bar['close']
    }


def module_gti_multi_tf(exchange, symbol: str) -> dict:
    """Calcula la matriz de TSI para los periodos configurados en W, D, 4h, 1h."""
    multi_gti_data = {}

    for tf in GTI_TIMEFRAMES:
        tf_key = tf.upper()
        df = fetch_klines(exchange, symbol, tf, limit=max(max(GTI_PERIODS) + 15, 60))
        
        if not df.empty and len(df) >= max(GTI_PERIODS):
            period_results = {}
            for p in GTI_PERIODS:
                tsi_series = calculate_pearson_tsi(df['close'], p)
                val = tsi_series.iloc[-1]
                
                if pd.notna(val):
                    # Condicional estricto de SC/SV para pintar la flecha
                    if val >= LIMIT_SC:
                        arrow = GTI_ARROW_UP
                    elif val <= LIMIT_SV:
                        arrow = GTI_ARROW_DOWN
                    else:
                        arrow = " 〇"  # Sin flecha dentro del rango neutral (-0.6 a 0.6)
                        
                    period_results[p] = {'val': val, 'arrow': arrow}
                else:
                    period_results[p] = {'val': 0.0, 'arrow': ''}
            
            multi_gti_data[tf_key] = period_results
        else:
            multi_gti_data[tf_key] = {p: {'val': 0.0, 'arrow': ''} for p in GTI_PERIODS}

    return multi_gti_data


# ==============================================================================
# === 4. MÓDULO 2: TENDENCIA MACRO & MICRO (TSI 2 INDEPENDIENTE) ===============
# ==============================================================================

def module_macro_tsi2(exchange, symbol: str) -> dict:
    macro_status = {}
    bullish_count = 0
    bearish_count = 0 

    tf_roles = {
        '1M': '(TREND SWING MACRO)',
        '1W': '(TREND SWING)',
        '1D': '(TRADE SWING) (trend scalp macro)'
    }

    for tf in MACRO_TIMEFRAMES:
        df_macro = fetch_klines(exchange, symbol, tf, limit=30)
        tf_key = tf.upper()
        role = tf_roles.get(tf_key, "")

        if not df_macro.empty and len(df_macro) >= 5:
            df_macro['tsi2'] = calculate_pearson_tsi(df_macro['close'], 2)
            val = df_macro.iloc[-1]['tsi2']

            if pd.notna(val):
                direction = "🔼" if val >= 0 else "🔻"
                state = f"{direction} ALCISTA" if val >= 0 else f"{direction} BAJISTA"
                
                if val >= 0:
                    bullish_count += 1
                else:
                    bearish_count += 1
                    
                macro_status[tf_key] = {'val': val, 'state': state, 'role': role}
            else:
                macro_status[tf_key] = {'val': 0.0, 'state': 'N/A', 'role': role}
        else:
            macro_status[tf_key] = {'val': 0.0, 'state': 'N/A', 'role': role}

    max_confluence = max(bullish_count, bearish_count)
    if max_confluence == 3:
        macro_color, macro_emoji = 'YELLOW', '🟡'
    elif max_confluence == 2:
        macro_color, macro_emoji = 'BLUE', '🔵'
    else:
        macro_color, macro_emoji = 'GRAY', '' # ⚪

    return {
        'status': macro_status,
        'color': macro_color,
        'emoji': macro_emoji
    }


def module_micro_tsi2_sc_sv(exchange, symbol: str) -> dict:
    micro_status = {}

    tf_roles = {
        '4H': '(trend scalp) (PRICE SWING)',
        '1H': '(trade scalp)',
        '15M': '(price scalp)'
    }

    for tf in MICRO_TIMEFRAMES:
        df_micro = fetch_klines(exchange, symbol, tf, limit=30)
        tf_key = tf.upper()
        role = tf_roles.get(tf_key, "")

        if not df_micro.empty and len(df_micro) >= 5:
            df_micro['tsi2'] = calculate_pearson_tsi(df_micro['close'], 2)
            val = df_micro.iloc[-1]['tsi2']

            if pd.notna(val):
                direction = "🔼" if val >= 0 else "🔻"
                if val >= LIMIT_SC:
                    tag = f"{direction}"
                elif val <= LIMIT_SV:
                    tag = f"{direction}"
                else:
                    tag = f"{direction}⚪"

                micro_status[tf_key] = {'val': val, 'tag': tag, 'role': role}
            else:
                micro_status[tf_key] = {'val': 0.0, 'tag': 'N/A', 'role': role}
        else:
            micro_status[tf_key] = {'val': 0.0, 'tag': 'N/A', 'role': role}

    return micro_status


# ==============================================================================
# === 5. MÓDULO 3: RSI INDEPENDIENTE ==========================================
# ==============================================================================

def module_rsi_standalone(series: pd.Series, period: int = 14) -> dict:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi_series = 100 - (100 / (1 + rs))
    rsi_val = rsi_series.iloc[-1]

    if rsi_val >= 70:
        label, emoji = "SOBRECOMPRA", "🔴"
    elif rsi_val <= 30:
        label, emoji = "SOBREVENTA", "🔵"
    else:
        label, emoji = "NEUTRO", "⚪"

    return {'val': rsi_val, 'label': label, 'emoji': emoji}


# ==============================================================================
# === 6. NOTIFICACIONES & AUXILIARES ===========================================
# ==============================================================================

def clean_html_for_console(text: str) -> str:
    text_clean = re.sub(r'<[^>]+>', '', text)
    text_clean = text_clean.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
    return text_clean


def send_telegram(text_html: str):
    if not TELEGRAM_ENABLED:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {'chat_id': TELEGRAM_CHAT_ID, 'text': text_html, 'parse_mode': 'HTML'}

    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
    session.mount('https://', HTTPAdapter(max_retries=retries))

    try:
        session.post(url, data=payload, timeout=12)
    except Exception as e:
        print(f"⚠️ Error envío Telegram: {e}")
    finally:
        session.close()


def format_html_for_email(text_tg: str) -> str:
    html_content = text_tg.replace("\n", "<br>")
    html_content = html_content.replace(
        "<code>", 
        "<span style='font-family: monospace; background-color: #f1f3f4; padding: 2px 6px; border-radius: 4px; color: #d93025; font-weight: bold;'>"
    ).replace("</code>", "</span>")
    html_content = html_content.replace("───────────────────────", "<hr style='border: 0; border-top: 1px solid #dadce0; margin: 12px 0;'>")

    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; background-color: #f8f9fa; padding: 20px; color: #202124;">
        <div style="max-width: 550px; background: #ffffff; padding: 24px; border-radius: 8px; border: 1px solid #e0e0e0; font-size: 14px; line-height: 1.6;">
            {html_content}
        </div>
    </body>
    </html>
    """


def module_send_email(subject: str, text_html: str, retries: int = 2):
    if not EMAIL_ENABLED or not EMAIL_SENDER or not EMAIL_PASSWORD:
        return

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = EMAIL_SENDER
    msg["To"] = EMAIL_RECEIVER or EMAIL_SENDER
    msg.attach(MIMEText(format_html_for_email(text_html), "html"))

    for attempt in range(retries):
        try:
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=10) as server:
                server.starttls()
                server.login(EMAIL_SENDER, EMAIL_PASSWORD)
                server.sendmail(EMAIL_SENDER, msg["To"], msg.as_string())
            return
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1)


# ==============================================================================
# === MÓDULO DE AUDIO ==========================================================
# ==============================================================================

SOUND_OBJECTS = {}
for color_key, path_file in SOUND_FILES.items():
    if os.path.exists(path_file):
        try:
            SOUND_OBJECTS[color_key] = pygame.mixer.Sound(path_file)
        except Exception as e:
            print(f"⚠️ Error cargando el archivo {path_file}: {e}")

def play_sound(color: str, duration_sec: int = 5):
    pass

def stop_sound():
    pass
    
def play_price_sound(is_up: bool):
    pass

# ==============================================================================
# === 7. CONSTRUCTOR MODULAR DE MENSAJES =======================================
# ==============================================================================

def build_notification_message(gti, gti_multi, macro, micro, rsi, price_str, now_str, is_periodic=False) -> str:
    """Construye el mensaje dinámicamente incluyendo la matriz GTI multi-tf identada."""
    msg = f"───────────────────────\n"
    if is_periodic:
        msg += f"<b>📢 REPORTE PROGRAMADO TOTAL ({SYMBOL})</b>\n"

    # MÓDULO MACRO
    if ENABLE_MACRO_NOTIF or is_periodic:
        msg += f"<b>{macro['emoji']} MACRO TENDENCIA (TSI 2): {macro['color']}</b>\n"
        msg += f"  • <b>Activo:</b> {SYMBOL} ({EXCHANGE_NAME.upper()}) {SIGNALS_TIMEFRAME}\n"
        msg += f"  • <b>Precio:</b> {price_str}\n"
        for tf_name, data in macro['status'].items():
            msg += f"  • <b>{tf_name}:</b> <code>{data['val']:.2f}</code> | {data['state']} {data['role']}\n"
        msg += f"───────────────────────\n"

    # MÓDULO MICRO
    if ENABLE_MICRO_NOTIF or is_periodic:
        msg += f"<b>📊 MICRO/INTRA TSI 2 (SC/SV ≥ {LIMIT_SC}):</b>\n"
        for tf_name, data in micro.items():
            msg += f"  • <b>{tf_name}:</b> <code>{data['val']:.2f}</code> | {data['tag']} {data['role']}\n"
        msg += f"───────────────────────\n"

    # MÓDULO GTI (SEÑAL GENERAL + MULTI TIMEFRAME DETALLADO)
    if ENABLE_GTI_NOTIF or is_periodic:
        msg += f"<b>{gti['emoji']} SEÑAL GTI ({SIGNALS_TIMEFRAME}): {gti['side']} {gti['color']}</b>\n"
        
        # Lectura multi-tf identada (Fila 1: 5, 11 | Fila 2: 14, 18, 30)
        for tf_name, periods_dict in gti_multi.items():
            p5 = f"_5: <code>{periods_dict[5]['val']:.2f}</code> {periods_dict[5]['arrow']}".strip()
            p11 = f"11: <code>{periods_dict[11]['val']:.2f}</code> {periods_dict[11]['arrow']}".strip()
            
            p14 = f"14: <code>{periods_dict[14]['val']:.2f}</code> {periods_dict[14]['arrow']}".strip()
            p18 = f"18: <code>{periods_dict[18]['val']:.2f}</code> {periods_dict[18]['arrow']}".strip()
            p30 = f"30: <code>{periods_dict[30]['val']:.2f}</code> {periods_dict[30]['arrow']}".strip()

            msg += f"  • <b>{tf_name}:</b>\n"
            msg += f"      └─ {p5} | {p11}\n"
            msg += f"      └─ {p14} | {p18} | {p30}\n"
            
        msg += f"───────────────────────\n"

    # MÓDULO RSI
    if ENABLE_RSI_NOTIF or is_periodic:
        msg += f"<b>{rsi['emoji']} RSI (14) {SIGNALS_TIMEFRAME}:</b> <code>{rsi['val']:.2f}</code> ({rsi['label']})\n"
        msg += f"───────────────────────\n"

    msg += f"<b>🕒 Fecha/Hora:</b> {now_str}\n"
    msg += f"───────────────────────\n"

    return msg


# ==============================================================================
# === 8. BUCLE PRINCIPAL (ORQUESTADOR) =========================================
# ==============================================================================

def main():
    global LAST_STATE
    
    # keyboard.add_hotkey('space', lambda: (stop_sound(), print("🔇 Alarma silenciada manualmente")))
    
    print(f"🚀 Conectando a {EXCHANGE_NAME.upper()} | Monitoreando {SYMBOL}...")
    print(f"⚙️ Interruptores -> MACRO: {ENABLE_MACRO_NOTIF} | MICRO: {ENABLE_MICRO_NOTIF} | GTI: {ENABLE_GTI_NOTIF} | RSI: {ENABLE_RSI_NOTIF}")
    print(f"⏰ Notificación Periódica: {'ACTIVADA (' + str(PERIODIC_NOTIF_MINUTES) + 'm)' if ENABLE_PERIODIC_FULL_NOTIF else 'DESACTIVADA'}")
    print("💡 Presiona la barra [ESPACIO] para silenciar la alarma activa.\n")
    
    try:
        exchange_class = getattr(ccxt, EXCHANGE_NAME)
        exchange = exchange_class({'enableRateLimit': True})
    except AttributeError:
        print(f"❌ El exchange '{EXCHANGE_NAME}' no es válido en CCXT.")
        return

    while True:
        try:
            df_signal = fetch_klines(exchange, SYMBOL, SIGNALS_TIMEFRAME, limit=100)

            if not df_signal.empty and len(df_signal) >= 30:
                
                gti = module_gti_signals(df_signal, ALERT_DIRECTION)
                gti_multi = module_gti_multi_tf(exchange, SYMBOL)
                macro = module_macro_tsi2(exchange, SYMBOL)
                micro = module_micro_tsi2_sc_sv(exchange, SYMBOL)
                rsi = module_rsi_standalone(df_signal['close'], period=14)

                now_time = time.time()
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                # --- COMPARACIÓN Y SONIDO DE PRECIO ---
                current_price = gti['price']
                prev_price = LAST_STATE.get('last_price')

                if prev_price is not None:
                    if current_price > prev_price:
                        price_arrow = "🔼"
                        is_price_up = True
                    elif current_price < prev_price:
                        price_arrow = "🔻"
                        is_price_up = False
                    else:
                        price_arrow = "►"
                        is_price_up = None

                    # 1. Reproducir sonido si el precio cambió
                    if is_price_up is not None:
                        play_price_sound(is_up=is_price_up)
                        print(f"🔔 CAMBIO DE PRECIO: ${prev_price:,.2f} ➔ ${current_price:,.2f} {price_arrow}")

                    # 2. Formatear string para el mensaje de Telegram
                    price_str = f"{price_arrow}<code>${current_price:,.2f}</code> (anterior: <code>${prev_price:,.2f}</code>)"
                    console_price_arrow = f" {price_arrow}"
                else:
                    price_str = f"<code>${current_price:,.2f}</code>"
                    console_price_arrow = ""

                # --- VERIFICACIÓN DE CAMBIOS POR MÓDULO ---
                macro_changed = (macro['color'] != LAST_STATE['macro_color'])
                
                micro_changed = any(
                    micro[tf]['tag'] != LAST_STATE['micro_states'].get(tf)
                    for tf in micro
                )
                
                gti_changed = (
                    gti['color'] != LAST_STATE['gti_color'] or
                    gti['side'] != LAST_STATE['gti_side']
                )

                rsi_changed = (rsi['label'] != LAST_STATE.get('rsi_label'))

                # --- LÓGICA DE ACTIVACIÓN DE ALERTA ---
                trigger_alert = False

                if ENABLE_MACRO_NOTIF and macro_changed and macro['color'] != 'GRAY':
                    trigger_alert = True

                if ENABLE_MICRO_NOTIF and micro_changed and any('SOBRE' in micro[tf]['tag'] for tf in micro):
                    trigger_alert = True

                if ENABLE_GTI_NOTIF and gti_changed and gti['color'] != 'GRAY':
                    trigger_alert = True

                if ENABLE_RSI_NOTIF and rsi_changed and rsi['label'] != 'NEUTRO':
                    trigger_alert = True

                # --- CONTROL DE NOTIFICACIÓN PERIÓDICA COMPLETA ---
                periodic_due = False
                if ENABLE_PERIODIC_FULL_NOTIF:
                    elapsed_min = (now_time - LAST_STATE['last_periodic_sent']) / 60.0
                    if elapsed_min >= PERIODIC_NOTIF_MINUTES:
                        periodic_due = True

                # --- PROCESAMIENTO DE ENVÍO DE NOTIFICACIONES TELEGRAM/MAIL ---
                if trigger_alert or periodic_due:
                    msg = build_notification_message(
                        gti, gti_multi, macro, micro, rsi, price_str, now_str, 
                        is_periodic=periodic_due
                    )

                    # CONSOLA NOTIFICACIONES
                    print(clean_html_for_console(msg))

                    # TELEGRAM NOTIFICACIONES
                    send_telegram(msg)

                    # MAIL NOTIFICACIONES
                    if EMAIL_ENABLED:
                        if periodic_due:
                            subject = f"📢 REPORTE PROGRAMADO - {SYMBOL} ({EXCHANGE_NAME.upper()})"
                        else:
                            subject = f"🚨 ALERTA {gti['color']} ({gti['side']}) - {SYMBOL}"
                        # module_send_email(subject=subject, text_html=msg)

                    # SOUND NOTIFICACIONES
                    # if ENABLE_GTI_NOTIF and gti['color'] != 'GRAY':
                    #     play_sound(gti['color'])

                    # Actualizar marcas de tiempo y estados enviadas
                    if periodic_due:
                        LAST_STATE['last_periodic_sent'] = now_time

                    LAST_STATE['gti_color'] = gti['color']
                    LAST_STATE['gti_side'] = gti['side']
                    LAST_STATE['macro_color'] = macro['color']
                    LAST_STATE['micro_states'] = {tf: micro[tf]['tag'] for tf in micro}
                    LAST_STATE['rsi_label'] = rsi['label']

                else:
                    if gti['color'] == 'GRAY':
                        stop_sound()
                    print(f"[{now_str}] 🔄 Monitoreando {SYMBOL} {SIGNALS_TIMEFRAME} (${current_price:,.2f}{console_price_arrow}) | GTI: {gti['color']} ({gti['side']}) | Macro: {macro['color']}")

                # Actualizamos el último precio registrado en memoria
                LAST_STATE['last_price'] = current_price

        except Exception as e:
            print(f"⚠️ Error en el orquestador principal: {e}")
            
        time.sleep(3)


if __name__ == '__main__':
    main()