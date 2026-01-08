import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { ArrowLeft, Download, AlertTriangle, CheckCircle2 } from 'lucide-react';
import RiskGauge from '../components/RiskGauge';
import AttentionChart from '../components/AttentionChart';
import RecommendationsCard from '../components/RecommendationsCard';

interface PredictionResult {
    probability: number;
    label: string;
    risk_level: string;
    attention_weights: Record<string, number>;
    shap_values: Record<string, number>;
    explanations_text: string[];
    recommendations: any;
    attention_plot?: string;
    shap_plot?: string;
}

const Results: React.FC = () => {
    const navigate = useNavigate();
    const [result, setResult] = useState<PredictionResult | null>(null);
    const [patientData, setPatientData] = useState<any>(null);

    useEffect(() => {
        const storedResult = sessionStorage.getItem('predictionResult');
        const storedPatientData = sessionStorage.getItem('patientData');
        if (storedResult) {
            setResult(JSON.parse(storedResult));
        } else {
            navigate('/predict');
        }
        if (storedPatientData) {
            setPatientData(JSON.parse(storedPatientData));
        }
    }, [navigate]);

    const downloadReport = () => {
        if (!result || !patientData) return;

        const timestamp = new Date().toLocaleString();

        // Build comprehensive report
        let report = `
╔════════════════════════════════════════════════════════════════════╗
║         DIABETES RISK ASSESSMENT REPORT                           ║
╚════════════════════════════════════════════════════════════════════╝

Generated: ${timestamp}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PATIENT INFORMATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Age:                    ${patientData.Age} years
Gender:                 ${patientData.Gender}

SYMPTOMS AND HEALTH INDICATORS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

`;

        // Add symptoms
        const symptoms = [
            { key: 'Polyuria', label: 'Excessive Urination' },
            { key: 'Polydipsia', label: 'Excessive Thirst' },
            { key: 'sudden weight loss', label: 'Sudden Weight Loss' },
            { key: 'weakness', label: 'General Weakness' },
            { key: 'Polyphagia', label: 'Excessive Hunger' },
            { key: 'Genital thrush', label: 'Genital Thrush' },
            { key: 'visual blurring', label: 'Blurred Vision' },
            { key: 'Itching', label: 'Itching' },
            { key: 'Irritability', label: 'Irritability' },
            { key: 'delayed healing', label: 'Delayed Wound Healing' },
            { key: 'partial paresis', label: 'Partial Paralysis' },
            { key: 'muscle stiffness', label: 'Muscle Stiffness' },
            { key: 'Alopecia', label: 'Hair Loss' },
            { key: 'Obesity', label: 'Obesity' }
        ];

        symptoms.forEach(symptom => {
            const value = patientData[symptom.key];
            const marker = value === 'Yes' ? '✓' : '✗';
            report += `${marker} ${symptom.label.padEnd(30)} ${value}\n`;
        });

        report += `

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PREDICTION RESULTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Risk Level:             ${result.risk_level}
Classification:         ${result.label}
Risk Probability:       ${(result.probability * 100).toFixed(1)}%

INTERPRETATION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

`;

        result.explanations_text.forEach((text, idx) => {
            report += `${idx + 1}. ${text}\n\n`;
        });

        report += `
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FEATURE IMPORTANCE (ATTENTION WEIGHTS)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The model focused most on these features:

`;

        const sortedAttention = Object.entries(result.attention_weights)
            .sort(([, a], [, b]) => b - a)
            .slice(0, 10);

        sortedAttention.forEach(([feature, weight], idx) => {
            const percentage = (weight * 100).toFixed(2);
            const bar = '█'.repeat(Math.floor(weight * 50));
            report += `${(idx + 1).toString().padStart(2)}. ${feature.padEnd(20)} ${percentage.padStart(6)}% ${bar}\n`;
        });

        report += `

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SHAP VALUES (IMPACT ON PREDICTION)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Positive values INCREASE risk, Negative values DECREASE risk:

`;

        const sortedShap = Object.entries(result.shap_values)
            .sort(([, a], [, b]) => Math.abs(b) - Math.abs(a));

        sortedShap.forEach(([feature, value]) => {
            const sign = value >= 0 ? '+' : '';
            const impact = value >= 0 ? 'INCREASES' : 'DECREASES';
            report += `${sign}${value.toFixed(4).padStart(8)} ${feature.padEnd(20)} ${impact} risk\n`;
        });

        if (result.recommendations) {
            report += `

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RECOMMENDATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

${result.recommendations.title}
${result.recommendations.summary}

PRIORITY ACTIONS:
`;

            if (result.recommendations.short_checklist) {
                result.recommendations.short_checklist.forEach((item: string, idx: number) => {
                    report += `\n${idx + 1}. ${item}`;
                });
            }

            if (result.recommendations.detail) {
                const detail = result.recommendations.detail;

                if (detail.medical_tests) {
                    report += `\n\nRECOMMENDED MEDICAL TESTS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
`;
                    detail.medical_tests.forEach((test: string, idx: number) => {
                        report += `\n${idx + 1}. ${test}`;
                    });
                }

                if (detail.diet_guidelines) {
                    report += `\n\nDIET GUIDELINES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FOODS TO AVOID:
`;
                    detail.diet_guidelines.foods_to_avoid?.forEach((food: string) => {
                        report += `\n  ✗ ${food}`;
                    });

                    report += `\n\nFOODS TO INCLUDE:
`;
                    detail.diet_guidelines.foods_to_include?.forEach((food: string) => {
                        report += `\n  ✓ ${food}`;
                    });

                    if (detail.diet_guidelines.sample_meals) {
                        report += `\n\nSAMPLE MEAL PLAN:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
`;
                        const meals = detail.diet_guidelines.sample_meals;
                        Object.entries(meals).forEach(([mealTime, meal]) => {
                            const formatted = mealTime.replace(/_/g, ' ').toUpperCase();
                            report += `\n${formatted}:\n  ${meal}\n`;
                        });
                    }
                }

                if (detail.exercise_plan) {
                    report += `\nEXERCISE PLAN:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Cardio:             ${detail.exercise_plan.cardio}
Strength Training:  ${detail.exercise_plan.strength_training}
Flexibility:        ${detail.exercise_plan.flexibility}

DAILY TIPS:
`;
                    detail.exercise_plan.daily_tips?.forEach((tip: string) => {
                        report += `\n  • ${tip}`;
                    });
                }

                if (detail.lifestyle_changes) {
                    report += `\n\nLIFESTYLE CHANGES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
`;
                    detail.lifestyle_changes.forEach((change: string) => {
                        report += `\n  • ${change}`;
                    });
                }

                if (detail.when_to_seek_help) {
                    report += `\n\nWHEN TO SEEK IMMEDIATE MEDICAL HELP:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
`;
                    detail.when_to_seek_help.forEach((symptom: string) => {
                        report += `\n  ⚠ ${symptom}`;
                    });
                }
            }
        }

        report += `

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DISCLAIMER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This report is generated by an AI model and is for informational purposes
only. It is NOT a substitute for professional medical advice, diagnosis,
or treatment. Always seek the advice of your physician or other qualified
health provider with any questions you may have regarding a medical
condition.

The predictions and recommendations are based on the information provided
and statistical models. Individual health situations may vary significantly.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Report End
`;

        // Create and download the file
        const blob = new Blob([report], { type: 'text/plain' });
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `diabetes_risk_report_${new Date().toISOString().split('T')[0]}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);
    };

    if (!result) return null;

    // Determine risk level styling and display
    const getRiskDisplay = () => {
        switch (result.risk_level) {
            case 'VERY_LOW_RISK':
                return {
                    color: 'bg-emerald-100 text-emerald-700',
                    icon: <CheckCircle2 className="w-6 h-6" />,
                    label: 'VERY LOW RISK',
                    isElevated: false
                };
            case 'LOW_RISK':
                return {
                    color: 'bg-green-100 text-green-700',
                    icon: <CheckCircle2 className="w-6 h-6" />,
                    label: 'LOW RISK',
                    isElevated: false
                };
            case 'MODERATE_RISK':
                return {
                    color: 'bg-yellow-100 text-yellow-700',
                    icon: <AlertTriangle className="w-6 h-6" />,
                    label: 'MODERATE RISK',
                    isElevated: true
                };
            case 'HIGH_RISK':
                return {
                    color: 'bg-orange-100 text-orange-700',
                    icon: <AlertTriangle className="w-6 h-6" />,
                    label: 'HIGH RISK',
                    isElevated: true
                };
            case 'VERY_HIGH_RISK':
                return {
                    color: 'bg-red-100 text-red-700',
                    icon: <AlertTriangle className="w-6 h-6" />,
                    label: 'CRITICAL - VERY HIGH RISK',
                    isElevated: true
                };
            default:
                return {
                    color: 'bg-gray-100 text-gray-700',
                    icon: <CheckCircle2 className="w-6 h-6" />,
                    label: result.risk_level.replace(/_/g, ' '),
                    isElevated: false
                };
        }
    };

    const riskDisplay = getRiskDisplay();
    const isHighRisk = riskDisplay.isElevated;

    return (
        <div className="container mx-auto px-6 py-12">
            <button onClick={() => navigate('/predict')} className="btn-secondary mb-8 inline-flex items-center space-x-2">
                <ArrowLeft className="w-5 h-5" />
                <span>Back to Form</span>
            </button>

            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="space-y-8"
            >
                {/* Header */}
                <div className="text-center">
                    <h1 className="text-4xl font-bold mb-4">Your Risk Assessment</h1>
                    <div className={`inline-flex items-center space-x-2 px-6 py-3 rounded-full ${riskDisplay.color}`}>
                        {riskDisplay.icon}
                        <span className="font-bold text-lg">{riskDisplay.label}</span>
                    </div>
                </div>

                {/* Risk Gauge */}
                <div className="card">
                    <h2 className="text-2xl font-bold mb-6 text-center">Risk Probability</h2>
                    <RiskGauge probability={result.probability} />
                    <p className="text-center text-gray-600 mt-4">
                        {(result.probability * 100).toFixed(1)}% probability of diabetes
                    </p>
                </div>

                {/* Explanations */}
                <div className="card">
                    <h2 className="text-2xl font-bold mb-4">What This Means</h2>
                    <div className="space-y-2">
                        {result.explanations_text.map((text, idx) => (
                            <p key={idx} className="text-gray-700 flex items-start space-x-2">
                                <span className="text-blue-600 font-bold">•</span>
                                <span>{text}</span>
                            </p>
                        ))}
                    </div>
                </div>

                {/* Visualizations */}
                <div className="grid md:grid-cols-2 gap-8">
                    {/* Attention Weights */}
                    <div className="card">
                        <h2 className="text-2xl font-bold mb-4">Feature Importance (Attention)</h2>
                        <AttentionChart data={result.attention_weights} />
                    </div>

                    {/* SHAP Values */}
                    <div className="card">
                        <h2 className="text-2xl font-bold mb-4">Impact on Prediction (SHAP)</h2>
                        {result.shap_plot ? (
                            <img src={`data:image/png;base64,${result.shap_plot}`} alt="SHAP Plot" className="w-full" />
                        ) : (
                            <AttentionChart data={result.shap_values} isShap />
                        )}
                    </div>
                </div>

                {/* Recommendations */}
                <RecommendationsCard recommendations={result.recommendations} isHighRisk={isHighRisk} riskLevel={result.risk_level} />

                {/* Download Button */}
                <div className="flex justify-center">
                    <button onClick={downloadReport} className="btn-primary inline-flex items-center space-x-2">
                        <Download className="w-5 h-5" />
                        <span>Download Full Report</span>
                    </button>
                </div>
            </motion.div>
        </div>
    );
};

export default Results;
