import matplotlib.pyplot as plt
import pandas as pd
import sys
import os

def main():
    if len(sys.argv) > 1:
        out_dir = sys.argv[1]
    else:
        out_dir = '.'
    csv_file = os.path.join(out_dir, 'metrics.csv')
    if not os.path.exists(csv_file):
        print('No metrics.csv found')
        return
    df = pd.read_csv(csv_file)
    os.makedirs(os.path.join(out_dir, 'plots'), exist_ok=True)
    # success_rate.png
    success_rate = df['success'].mean()
    fig, ax = plt.subplots()
    ax.bar(['Success Rate'], [success_rate])
    ax.set_ylim(0, 1)
    plt.savefig(os.path.join(out_dir, 'plots/success_rate.png'))
    plt.close()
    # collision_rate.png
    collision_rate = df['collision'].mean()
    fig, ax = plt.subplots()
    ax.bar(['Collision Rate'], [collision_rate])
    plt.savefig(os.path.join(out_dir, 'plots/collision_rate.png'))
    plt.close()
    # min_clearance_boxplot.png
    fig, ax = plt.subplots()
    ax.boxplot(df['min_clearance_m'])
    plt.savefig(os.path.join(out_dir, 'plots/min_clearance_boxplot.png'))
    plt.close()

if __name__ == '__main__':
    main()