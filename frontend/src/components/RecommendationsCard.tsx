import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { ChevronDown, ChevronUp } from 'lucide-react';

interface RecommendationsCardProps {
    recommendations: any;
    isHighRisk: boolean;
}

const RecommendationsCard: React.FC<RecommendationsCardProps> = ({ recommendations, isHighRisk }) => {
    const [expandedSections, setExpandedSections] = useState<string[]>([]);

    const toggleSection = (section: string) => {
        setExpandedSections(prev =>
            prev.includes(section)
                ? prev.filter(s => s !== section)
                : [...prev, section]
        );
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className={`card ${isHighRisk ? 'border-l-4 border-red-500' : 'border-l-4 border-green-500'}`}
        >
            <div className="mb-6">
                <h2 className="text-3xl font-bold mb-2">{recommendations.title}</h2>
                <p className="text-gray-700">{recommendations.summary}</p>
            </div>

            {/* Short Checklist */}
            <div className="mb-6">
                <h3 className="text-xl font-bold mb-3">Action Checklist</h3>
                <div className="space-y-2">
                    {recommendations.short_checklist.map((item: string, idx: number) => (
                        <div key={idx} className="flex items-start space-x-3">
                            <div className={`mt-1 flex-shrink-0 w-6 h-6 rounded-full ${isHighRisk ? 'bg-red-500' : 'bg-green-500'
                                } flex items-center justify-center text-white text-sm font-bold`}>
                                {idx + 1}
                            </div>
                            <p className="text-gray-700">{item}</p>
                        </div>
                    ))}
                </div>
            </div>

            {/* Detailed Sections */}
            <div className="space-y-4">
                {Object.entries(recommendations.detail).map(([key, value]) => {
                    const isExpanded = expandedSections.includes(key);
                    const title = key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());

                    return (
                        <div key={key} className="border border-gray-200 rounded-lg overflow-hidden">
                            <button
                                onClick={() => toggleSection(key)}
                                className="w-full px-4 py-3 bg-gray-50 hover:bg-gray-100 flex items-center justify-between transition"
                            >
                                <span className="font-semibold">{title}</span>
                                {isExpanded ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
                            </button>

                            {isExpanded && (
                                <motion.div
                                    initial={{ height: 0 }}
                                    animate={{ height: 'auto' }}
                                    exit={{ height: 0 }}
                                    className="px-4 py-3 bg-white"
                                >
                                    {Array.isArray(value) ? (
                                        <ul className="list-disc list-inside space-y-1">
                                            {value.map((item: string, idx: number) => (
                                                <li key={idx} className="text-gray-700">{item}</li>
                                            ))}
                                        </ul>
                                    ) : typeof value === 'object' ? (
                                        <div className="space-y-2">
                                            {Object.entries(value).map(([subKey, subValue]) => (
                                                <div key={subKey}>
                                                    <p className="font-medium text-gray-900">
                                                        {subKey.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}:
                                                    </p>
                                                    {Array.isArray(subValue) ? (
                                                        <ul className="list-disc list-inside ml-4 mt-1">
                                                            {subValue.map((item: string, idx: number) => (
                                                                <li key={idx} className="text-gray-700">{item}</li>
                                                            ))}
                                                        </ul>
                                                    ) : typeof subValue === 'object' ? (
                                                        <div className="ml-4 mt-1 space-y-1">
                                                            {Object.entries(subValue).map(([k, v]) => (
                                                                <p key={k} className="text-gray-700">
                                                                    <span className="font-medium">{k.replace(/_/g, ' ')}:</span> {v as string}
                                                                </p>
                                                            ))}
                                                        </div>
                                                    ) : (
                                                        <p className="text-gray-700 ml-4">{String(subValue)}</p>
                                                    )}
                                                </div>
                                            ))}
                                        </div>
                                    ) : (
                                        <p className="text-gray-700">{String(value)}</p>
                                    )}
                                </motion.div>
                            )}
                        </div>
                    );
                })}
            </div>
        </motion.div>
    );
};

export default RecommendationsCard;
