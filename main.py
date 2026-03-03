import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon
from matplotlib.ticker import FuncFormatter
import matplotlib.font_manager as fm
import matplotlib as mpl
import sys

# =============================
# CONFIGURATION
# =============================
STOCK = 'AAPL'
SHORT_WINDOW = 20
LONG_WINDOW = 50
FPS = 60
ZOOM_POINTS = 100
BG_COLOR = '#0d1117'
PRICE_COLOR = '#FFFFFF'
SHORT_MA_COLOR = '#00FFFF'
LONG_MA_COLOR = '#FFA500'
BUY_COLOR = '#00FF00'
SELL_COLOR = '#FF3333'
GRID_COLOR = '#22262c'
FONT_SIZE = 18
FONT_FAMILY = 'DejaVu Sans'

# =============================
# DATA LOADING & SIGNALS
# =============================
def fetch_data(stock):
    data = yf.download(stock, period='6mo', interval='1d')
    data = data.dropna()
    return data

def compute_indicators(data):
    data['Short_MA'] = data['Close'].rolling(window=SHORT_WINDOW).mean()
    data['Long_MA'] = data['Close'].rolling(window=LONG_WINDOW).mean()
    data['Buy'] = ((data['Short_MA'] > data['Long_MA']) & (data['Short_MA'].shift(1) <= data['Long_MA'].shift(1)))
    data['Sell'] = ((data['Short_MA'] < data['Long_MA']) & (data['Short_MA'].shift(1) >= data['Long_MA'].shift(1)))
    return data

def get_signals(data):
    buys = data[data['Buy']]
    sells = data[data['Sell']]
    return buys, sells

# =============================
# ANIMATION LOGIC
# =============================
def animate_chart(data, buys, sells, export_mp4=False):
    mpl.rcParams['axes.facecolor'] = BG_COLOR
    mpl.rcParams['figure.facecolor'] = BG_COLOR
    mpl.rcParams['savefig.facecolor'] = BG_COLOR
    mpl.rcParams['grid.color'] = GRID_COLOR
    mpl.rcParams['grid.linestyle'] = '--'
    mpl.rcParams['grid.alpha'] = 0.3
    mpl.rcParams['font.size'] = FONT_SIZE
    mpl.rcParams['font.family'] = FONT_FAMILY
    mpl.rcParams['axes.labelcolor'] = '#CCCCCC'
    mpl.rcParams['xtick.color'] = '#CCCCCC'
    mpl.rcParams['ytick.color'] = '#CCCCCC'

    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.grid(True)

    # Format axes
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: data.index[int(x)].strftime('%b %d') if int(x) < len(data.index) else ''))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'${y:,.2f}'))
    ax.tick_params(axis='x', labelsize=FONT_SIZE)
    ax.tick_params(axis='y', labelsize=FONT_SIZE)
    ax.set_title(f'{STOCK} Cinematic Strategy Replay', color='#FFFFFF', fontsize=FONT_SIZE+6, pad=20)

    # Prepare lines
    # Cinematic line styles
    price_line, = ax.plot([], [], PRICE_COLOR, lw=4, label='Price', alpha=0.95, zorder=3)
    price_shadow, = ax.plot([], [], '#444444', lw=8, alpha=0.25, zorder=2)
    short_ma_line, = ax.plot([], [], SHORT_MA_COLOR, lw=3, label=f'Short MA ({SHORT_WINDOW})', alpha=0.95, zorder=3)
    short_ma_shadow, = ax.plot([], [], '#00cccc', lw=7, alpha=0.18, zorder=2)
    long_ma_line, = ax.plot([], [], LONG_MA_COLOR, lw=3, label=f'Long MA ({LONG_WINDOW})', alpha=0.95, zorder=3)
    long_ma_shadow, = ax.plot([], [], '#cc8400', lw=7, alpha=0.18, zorder=2)
    buy_scatter = ax.scatter([], [], marker='^', s=120, color=BUY_COLOR, edgecolor='black', zorder=5, label='Buy')
    sell_scatter = ax.scatter([], [], marker='v', s=120, color=SELL_COLOR, edgecolor='black', zorder=5, label='Sell')
    perf_text = ax.text(0.01, 0.97, '', color='#FFFFFF', fontsize=FONT_SIZE+2, fontweight='bold', transform=ax.transAxes, va='top', ha='left', alpha=0.0)

    # Legend
    leg = ax.legend(loc='upper left', fontsize=FONT_SIZE, facecolor=BG_COLOR, edgecolor='#333333')
    for text in leg.get_texts():
        text.set_color('#CCCCCC')

    # Animation state
    total_frames = len(data)
    fade_frames = 30
    zoom_frames = ZOOM_POINTS
    ease = lambda t: 1 - np.cos(np.pi * t / 2)  # Smooth ease-in


    def update(frame):
        # Only start animation after enough data for moving averages

        # Always animate price from frame 0
        end = frame + 1
        x = np.arange(end)
        price_vals = data['Close'].values[:end]
        price_line.set_data(x, price_vals)
        price_shadow.set_data(x, price_vals)

        # Fade-in effect for price
        fade_alpha = min(1.0, frame / fade_frames)
        price_line.set_alpha(fade_alpha)
        perf_text.set_alpha(fade_alpha)

        # Animate short MA only when enough data
        if end >= SHORT_WINDOW:
            short_ma_valid = ~np.isnan(data['Short_MA'].values[:end])
            short_ma_line.set_data(x[short_ma_valid], data['Short_MA'].values[:end][short_ma_valid])
            short_ma_line.set_alpha(fade_alpha)
            short_ma_shadow.set_data(x[short_ma_valid], data['Short_MA'].values[:end][short_ma_valid])
            short_ma_shadow.set_alpha(fade_alpha)
        else:
            short_ma_line.set_data([], [])
            short_ma_line.set_alpha(0)
            short_ma_shadow.set_data([], [])
            short_ma_shadow.set_alpha(0)

        # Animate long MA only when enough data
        if end >= LONG_WINDOW:
            long_ma_valid = ~np.isnan(data['Long_MA'].values[:end])
            long_ma_line.set_data(x[long_ma_valid], data['Long_MA'].values[:end][long_ma_valid])
            long_ma_line.set_alpha(fade_alpha)
            long_ma_shadow.set_data(x[long_ma_valid], data['Long_MA'].values[:end][long_ma_valid])
            long_ma_shadow.set_alpha(fade_alpha)
        else:
            long_ma_line.set_data([], [])
            long_ma_line.set_alpha(0)
            long_ma_shadow.set_data([], [])
            long_ma_shadow.set_alpha(0)

        # Fix y-limits for first frame to avoid singular transformation
        if len(price_vals) > 1:
            ymin, ymax = np.min(price_vals), np.max(price_vals)
            pad = (ymax - ymin) * 0.15 if ymax > ymin else 1.0
            ax.set_ylim(ymin - pad, ymax + pad)
        else:
            ax.set_ylim(price_vals[0] - 1, price_vals[0] + 1)

        # Buy/Sell signals
        buy_idx = buys.index[buys.index < data.index[end-1]]
        sell_idx = sells.index[sells.index < data.index[end-1]]
        buy_x = [data.index.get_loc(idx) for idx in buy_idx]
        buy_y = [data.loc[idx, 'Close'] for idx in buy_idx]
        sell_x = [data.index.get_loc(idx) for idx in sell_idx]
        sell_y = [data.loc[idx, 'Close'] for idx in sell_idx]
        buy_scatter.set_offsets(np.c_[buy_x, buy_y] if buy_x else np.empty((0,2)))
        sell_scatter.set_offsets(np.c_[sell_x, sell_y] if sell_x else np.empty((0,2)))

        # Auto-scroll and zoom
        if end > zoom_frames:
            start = end - zoom_frames
            ax.set_xlim(start, end)
            ydata = data['Close'].values[start:end]
            ymin, ymax = np.min(ydata), np.max(ydata)
            pad = (ymax - ymin) * 0.15
            ax.set_ylim(ymin - pad, ymax + pad)
        else:
            ax.set_xlim(0, zoom_frames)
            ydata = data['Close'].values[:end]
            ymin, ymax = np.min(ydata), np.max(ydata)
            pad = (ymax - ymin) * 0.15
            ax.set_ylim(ymin - pad, ymax + pad)

        # Performance text (live update)
            if buy_x and end-1 < len(data['Close'].values):
                first_buy = buy_x[0]
                if first_buy < len(data['Close'].values):
                    last_price = float(data['Close'].values[end-1])
                    first_price = float(data['Close'].values[first_buy])
                    perf = (last_price - first_price) / first_price * 100
                    perf_text.set_text(f'Performance: {perf:+.2f}%')
                else:
                    perf_text.set_text('Performance: N/A')
            else:
                perf_text.set_text('Performance: N/A')

        # Easing transition (for smoothness)
        if frame < total_frames - 1:
            ax.figure.canvas.draw_idle()

        return price_line, price_shadow, short_ma_line, short_ma_shadow, long_ma_line, long_ma_shadow, buy_scatter, sell_scatter, perf_text

    ani = animation.FuncAnimation(
        fig, update, frames=total_frames, interval=1000/FPS, blit=False, repeat=False
    )

    # MP4 Export option
    if export_mp4:
        ani.save('cinematic_strategy_replay.mp4', writer='ffmpeg', dpi=120, fps=FPS)
        print('MP4 export complete: cinematic_strategy_replay.mp4')
    else:
        plt.show()

# =============================
# MAIN ENTRY
# =============================
def main():
    export_mp4 = '--mp4' in sys.argv
    stock = STOCK
    if len(sys.argv) > 1 and sys.argv[1] != '--mp4':
        stock = sys.argv[1]
    print(f'Loading data for {stock}...')
    data = fetch_data(stock)
    data = compute_indicators(data)
    buys, sells = get_signals(data)
    animate_chart(data, buys, sells, export_mp4=export_mp4)

if __name__ == '__main__':
    main()
