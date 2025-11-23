import React, { useEffect, useRef } from 'react';
import { motion } from 'framer-motion';

interface RiskGaugeProps {
    probability: number;
}

const RiskGauge: React.FC<RiskGaugeProps> = ({ probability }) => {
    const canvasRef = useRef<HTMLCanvasElement>(null);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const centerX = canvas.width / 2;
        const centerY = canvas.height / 2;
        const radius = 120;

        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Draw background arc
        ctx.beginPath();
        ctx.arc(centerX, centerY, radius, Math.PI, 2 * Math.PI);
        ctx.lineWidth = 20;
        ctx.strokeStyle = '#e5e7eb';
        ctx.lineCap = 'round';
        ctx.stroke();

        // Draw colored arc based on probability
        const endAngle = Math.PI + (probability * Math.PI);
        const gradient = ctx.createLinearGradient(centerX - radius, centerY, centerX + radius, centerY);

        if (probability < 0.3) {
            gradient.addColorStop(0, '#10b981');
            gradient.addColorStop(1, '#34d399');
        } else if (probability < 0.7) {
            gradient.addColorStop(0, '#f59e0b');
            gradient.addColorStop(1, '#fbbf24');
        } else {
            gradient.addColorStop(0, '#ef4444');
            gradient.addColorStop(1, '#f87171');
        }

        ctx.beginPath();
        ctx.arc(centerX, centerY, radius, Math.PI, endAngle);
        ctx.strokeStyle = gradient;
        ctx.stroke();

        // Draw percentage text
        ctx.font = 'bold 48px sans-serif';
        ctx.fillStyle = '#1f2937';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${(probability * 100).toFixed(0)}%`, centerX, centerY - 10);

        // Draw label
        ctx.font = '16px sans-serif';
        ctx.fillStyle = '#6b7280';
        ctx.fillText('Risk Level', centerX, centerY + 30);

    }, [probability]);

    return (
        <motion.div
            initial={{ scale: 0.8, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            transition={{ duration: 0.5 }}
            className="flex justify-center"
        >
            <canvas ref={canvasRef} width={300} height={200} />
        </motion.div>
    );
};

export default RiskGauge;
