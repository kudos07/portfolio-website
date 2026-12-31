"use client";
import { useState } from "react";
import { FaChevronDown } from "react-icons/fa";

const EXPERIENCES = [
  {
    role: "AI Engineer",
    company: "Coupa",
    duration: "Jul 2026 - Present",
    location: "Bangalore, KA, India",
    bullets: [
      "Served as a founding engineer on the Domain-Specific Language Model (DSLM) team.",
      "Built a supervised multiclass classification pipeline to predict RFx categories (RFI, RFP, or RFQ) from unstructured sourcing data.",
      "Prepared 400,000 records from Amazon S3 through exploratory analysis, cleaning, and preprocessing. Used sourcing domain knowledge and Claude Opus 5.5 to correct labels, then stratified the training, validation, and test splits to preserve class proportions.",
      "Fine-tuned and benchmarked Gemma, GPT-OSS 20B, NVIDIA Nemotron, and Lightning with LoRA on Amazon SageMaker. Achieved 99% accuracy and a 98% F1 score on held-out production data. Deployed via Amazon Bedrock, then switched inference from GPT-OSS 20B to Laya, cutting hourly costs by 71.5% from $4.71 to $1.34.",
      "Built a Python and JavaScript framework to evaluate 11 production Sourcing agents across 100–150 customer sessions each week using New Relic and Metabase logs.",
      "Designed LLM-as-a-judge prompts and scoring rubrics for Claude Sonnet 5.5 on Amazon Bedrock to assess groundedness, faithfulness, and output quality. Combined automated validation with manual review.",
      "Built a centralized dashboard with aggregate and per-agent evaluation reports, expanding coverage from one early access customer to all customers.",
      "Optimized six production agents by caching results, selecting models, and removing redundant calls. Reduced costs from $4.50–$6.00 to $0.30–$0.50 per session while maintaining output quality.",
    ],
    tech: [
      "Python", "JavaScript", "Amazon S3", "Amazon SageMaker", "Amazon Bedrock",
      "LoRA", "Claude", "New Relic", "Metabase",
    ],
  },
  {
    role: "AI Software Research Volunteer",
    company: "Schizophrenia & Psychosis Action Alliance",
    duration: "Jul 2025 - Jun 2026",
    location: "Remote, US",
    bullets: [
      "Built RAG-based structured extraction with JSON Schema guardrails, lifting parse success from 78% to 96% and cutting hallucinations by 25%.",
      "Ran 50+ MLflow experiments across models, prompts, chunking, and retrieval to systematically tune extraction quality.",
      "Shipped a FastAPI + Celery + Redis + PostgreSQL pipeline that processes 1.2-2k records/hour with under 2% timeouts and 35% fewer repeat LLM calls.",
      "Stored model outputs in PostgreSQL and performed slice analysis by county and service tag to identify error patterns, prioritize fixes, and support downstream product and operational decisions.",
      "Built production dbt models with incremental loads, snapshots, Jinja macros, tests, and documentation to monitor schema compliance and data quality across large datasets.",
      "Partnered with business stakeholders to ship a React and TypeScript review interface for sampling and triage, and communicated quality trends and model behavior clearly to support feature planning and decision-making.",
    ],
    tech: ["Python", "RAG", "Gemini Flash", "MLflow", "FastAPI", "Celery", "Redis", "PostgreSQL", "React.js", "TypeScript"],
  },
  {
    role: "Research Assistant",
    company: "Stony Brook University",
    duration: "Jan 2025 - May 2025",
    location: "Stony Brook, NY, US",
    bullets: [
      "Built Python pipelines to clean and preprocess unstructured data from web pages, PDFs, and other raw formats, version-controlled with Git for reproducibility and collaboration",
    ],
    tech: ["PySpark", "NumPy", "Pandas"],
  },
  {
    role: "Data Science Intern",
    company: "Ford Motor Company",
    duration: "May 2024 - Aug 2024",
    location: "Dearborn, MI, US",
    bullets: [
      "Built scalable ETL pipelines in BigQuery and GCP to support end-to-end ML workflows for anomaly detection on manufacturing sensor streams.",
      "Trained Isolation Forest and One-Class SVM models that achieved 78% recall and 73% precision for early fault detection.",
      "Turned anomaly insights into fixes by explaining model behavior and findings to both engineering and leadership teams.",
    ],
    tech: ["Python", "scikit-learn", "Pandas", "matplotlib", "GCP", "Anomaly Detection"],
  },
  {
    role: "Founding Data Scientist",
    company: "Napuor",
    duration: "Mar 2022 - Aug 2023",
    location: "Banaglore, KA, India",
    bullets: [
      "Deployed XGBoost demand-forecasting models on GCP with FastAPI and Docker, reducing forecast error by 18% across 30+ SKUs.",
      "Designed Spark / Hive / Kafka pipelines and SQL-based ETL that cut deployment time by 40% and supported 1K+ events per day.",
      "Lifted marketing ROI by 30% through clustering 10K+ customers into high-value segments and validating promotions with A/B tests (+7% conversion).",
    ],
    tech: [
      "XGBoost",
      "FastAPI",
      "Docker",
      "BigQuery",
      "GCP",
      "A/B Testing",
      "Kafka",
      "Spark",
      "Hive",
      "scikit-learn",
      "Clustering",
      "Marketing",
    ],
  },
];

export default function Experience() {
  const [openIndex, setOpenIndex] = useState<number | null>(0);

  const toggle = (i: number) => {
    setOpenIndex(openIndex === i ? null : i);
  };

  return (
    <section id="experience" className="section-top px-4 pb-20 pt-24 sm:px-8 sm:pt-28 lg:px-12">
      <div className="mx-auto max-w-3xl">
        <h2 className="section-title reveal-title mb-12 text-center text-3xl sm:text-4xl">
          <span className="section-title-accent">Experience</span>
        </h2>

        <div className="divide-y divide-[var(--line-soft)] border-y border-[var(--line-soft)]">
          {EXPERIENCES.map((exp, i) => (
            <div key={i}>
              <button
                className="flex w-full items-start justify-between gap-4 py-5 text-left transition-colors hover:bg-[var(--bg-1)]/60"
                onClick={() => toggle(i)}
              >
                <div className="min-w-0">
                  <h3 className="font-display text-lg font-medium tracking-tight text-[var(--text-main)] sm:text-xl">
                    {exp.role}
                  </h3>
                  <p className="mt-0.5 text-sm text-[var(--text-soft)]">{exp.company}</p>
                  <p className="mt-1 text-xs font-medium tracking-wide text-[var(--accent)]">
                    {exp.duration} · {exp.location}
                  </p>
                </div>
                <FaChevronDown
                  className={`mt-1 shrink-0 transition-transform duration-300 ${
                    openIndex === i ? "rotate-180 text-[var(--accent)]" : "text-[var(--text-soft)]"
                  }`}
                />
              </button>

              <div
                className={`grid transition-all duration-500 ${
                  openIndex === i ? "grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"
                }`}
              >
                <div className="min-h-0 overflow-hidden pr-8">
                  <ul className="list-disc space-y-2 pl-5 text-sm leading-relaxed text-[var(--text-soft)]">
                    {exp.bullets.map((b, idx) => (
                      <li key={idx}>{b}</li>
                    ))}
                  </ul>
                  {exp.tech?.length > 0 && (
                    <div className="mt-4 flex flex-wrap gap-2 pb-6">
                      {exp.tech.map((t, idx) => (
                        <span key={idx} className="tag">
                          {t}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
