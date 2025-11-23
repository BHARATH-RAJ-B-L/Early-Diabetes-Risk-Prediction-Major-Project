import React from 'react';
import { Bar } from 'react-chartjs-2';
import {
    Chart as ChartJS,
    CategoryScale,
    LinearScale,
    BarElement,
    Title,
    Tooltip,
    Legend
} from 'chart.js';

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend);

interface AttentionChartProps {
    data: Record<string, number>;
    isShap?: boolean;
}

const AttentionChart: React.FC<AttentionChartProps> = ({ data, isShap = false }) => {
    // Get top 10 features
    const sortedEntries = Object.entries(data)
        .sort((a, b) => (isShap ? Math.abs(b[1]) - Math.abs(a[1]) : b[1] - a[1]))
        .slice(0, 10);

    const labels = sortedEntries.map(([key]) => key);
    const values = sortedEntries.map(([, value]) => value);

    const chartData = {
        labels,
        datasets: [
            {
                label: isShap ? 'SHAP Value' : 'Attention Weight',
                data: values,
                backgroundColor: isShap
                    ? values.map(v => v > 0 ? 'rgba(239, 68, 68, 0.7)' : 'rgba(78, 205, 196, 0.7)')
                    : 'rgba(59, 130, 246, 0.7)',
                borderColor: isShap
                    ? values.map(v => v > 0 ? 'rgb(239, 68, 68)' : 'rgb(78, 205, 196)')
                    : 'rgb(59, 130, 246)',
                borderWidth: 2,
            },
        ],
    };

    const options = {
        indexAxis: 'y' as const,
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                display: false,
            },
            tooltip: {
                callbacks: {
                    label: (context: any) => {
                        return `${context.dataset.label}: ${context.parsed.x.toFixed(4)}`;
                    },
                },
            },
        },
        scales: {
            x: {
                beginAtZero: true,
                grid: {
                    color: 'rgba(0, 0, 0, 0.05)',
                },
            },
            y: {
                grid: {
                    display: false,
                },
            },
        },
    };

    return (
        <div className="h-96">
            <Bar data={chartData} options={options} />
        </div>
    );
};

export default AttentionChart;
