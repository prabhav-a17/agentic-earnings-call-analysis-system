import { motion } from "motion/react";
import { useMemo, type ReactNode } from "react";
import { Link, useParams } from "react-router-dom";
import { useCalls, useReview } from "../api/client";
import type { CallIndexEntry, CallReview } from "../api/types";
import { TopicBars, TrendBars, VerdictLegend } from "../components/Charts";
import TickerSearch from "../components/TickerSearch";
import { Button, PillLink, Skeleton, StateCard, VerdictBar } from "../components/primitives";
import { dateLabel, periodLabel, plural, quarterLabel, TOPIC_LABEL } from "../format";
import { answerRate, companies, companyDetail, companyHeadline, type TopicStat } from "../insights";
import { gentle, reveal, snappy, stagger } from "../motion/presets";

function Block({ title, intro, children }: { title: string; intro?: string; children: ReactNode }) {
  return (
    <section className="mx-auto max-w-[1080px] px-6 pt-24">
      <motion.div variants={stagger(0.06)} initial="hidden" whileInView="show" viewport={{ once: true, margin: "-80px" }}>
        <motion.h2 variants={reveal} className="text-display max-w-[24ch] text-balance">
          {title}
        </motion.h2>
        {intro && (
          <motion.p variants={reveal} className="mt-4 max-w-[700px] text-[19px] leading-[1.45] text-ink-2">
            {intro}
          </motion.p>
        )}
      </motion.div>
      <div className="mt-10">{children}</div>
    </section>
  );
}

/** Topics across every call up to the latest one, from that call's pressure grid. */
function topicsAcrossCalls(review: CallReview | undefined): TopicStat[] {
  if (!review) return [];
  const totals = new Map<string, TopicStat>();
  for (const row of review.pressure) {
    if (row.topic === "other") continue;
    const stat = totals.get(row.topic) ?? { topic: row.topic, label: TOPIC_LABEL[row.topic] ?? row.topic, questions: 0, answered: 0, partial: 0, deflected: 0 };
    stat.questions += row.questions;
    stat.partial += row.partial;
    stat.deflected += row.deflected;
    totals.set(row.topic, stat);
  }
  const stats = [...totals.values()];
  stats.forEach((s) => (s.answered = Math.max(0, s.questions - s.partial - s.deflected)));
  return stats.sort((a, b) => b.questions - a.questions);
}

function topicsIntro(stats: TopicStat[]): string {
  if (!stats.length) return "";
  const top = stats[0];
  const held = [...stats].filter((s) => s.questions >= 3).sort((a, b) => (b.partial + b.deflected) / b.questions - (a.partial + a.deflected) / a.questions)[0];
  let text = `The most-asked topic is ${top.label.toLowerCase()} (${plural(top.questions, "question")}).`;
  if (held) text += ` Management was least forthcoming on ${held.label.toLowerCase()}: ${held.partial + held.deflected} of ${held.questions} questions weren't fully answered.`;
  return text;
}

function CallRow({ call }: { call: CallIndexEntry }) {
  return (
    <motion.li variants={reveal}>
      <Link to={`/calls/${call.call_id}`} className="group block">
        <motion.div
          whileHover={{ x: 4 }}
          transition={snappy}
          className="grid items-center gap-x-6 gap-y-3 rounded-[var(--radius-tile)] bg-surface px-5 py-4 ring-1 ring-hairline/60 sm:grid-cols-[150px_1fr_200px_24px]"
        >
          <div>
            <p className="text-[19px] font-semibold tracking-[-0.02em]">{quarterLabel(call.fiscal_quarter)}</p>
            <p className="text-[13px] text-ink-2">{dateLabel(call.call_date)}</p>
          </div>
          <p className="text-[16px] text-ink">
            <span className="font-semibold">
              {call.answered ?? 0} of {call.questions}
            </span>{" "}
            fully answered
            <span className="text-ink-2">
              {" "}
              {"·"} {call.deflected ?? 0} dodged
              {call.period_label ? ` · covers ${periodLabel(call.period_label)}` : ""}
              {call.origin === "upload" ? " · uploaded" : ""}
            </span>
          </p>
          <VerdictBar answered={call.answered ?? 0} partial={call.partial ?? 0} deflected={call.deflected ?? 0} height={8} />
          <span className="hidden text-[17px] font-semibold text-gold-dark sm:block">{"›"}</span>
        </motion.div>
      </Link>
    </motion.li>
  );
}

function CompanySkeleton() {
  return (
    <div className="mx-auto max-w-[1080px] px-6 pt-16" aria-label="Loading the company">
      <Skeleton className="h-4 w-40" />
      <Skeleton className="mt-5 h-16 w-[50%] rounded-2xl" />
      <Skeleton className="mt-5 h-6 w-[70%]" />
      <Skeleton className="mt-14 h-[280px] rounded-[var(--radius-card)]" />
    </div>
  );
}

export default function Company() {
  const { ticker = "" } = useParams();
  const symbol = ticker.toUpperCase();
  const { data: index, error, isPending, refetch } = useCalls();
  const company = useMemo(() => companies(index).find((c) => c.ticker === symbol), [index, symbol]);
  const latest = company?.calls[company.calls.length - 1];
  const { data: latestReview, isPending: topicsPending } = useReview(latest?.call_id);
  const topics = useMemo(() => topicsAcrossCalls(latestReview), [latestReview]);

  if (isPending) return <CompanySkeleton />;
  if (error)
    return (
      <div className="px-6 pt-24">
        <StateCard tone="error" title="Couldn't load this company" action={<Button onClick={() => refetch()}>Try again</Button>}>
          {error.message}
        </StateCard>
      </div>
    );
  if (!company || !latest)
    return (
      <div className="mx-auto max-w-[720px] px-6 pt-20 text-center">
        <motion.div variants={stagger(0.08)} initial="hidden" animate="show">
          <motion.p variants={reveal} className="text-eyebrow">
            {symbol}
          </motion.p>
          <motion.h1 variants={reveal} className="text-display mt-3 text-balance">
            We haven't analyzed {symbol} yet
          </motion.h1>
          <motion.p variants={reveal} className="mx-auto mt-4 max-w-[520px] text-[19px] leading-[1.45] text-ink-2">
            Upload one of its earnings call transcripts and we'll analyze it here. It takes a few minutes.
          </motion.p>
          <motion.div variants={reveal} className="mt-8">
            <PillLink to={`/analyze?ticker=${encodeURIComponent(symbol)}`}>Analyze {symbol}</PillLink>
          </motion.div>
          <motion.div variants={reveal} className="relative z-10 mx-auto mt-14 max-w-[560px]">
            <p className="mb-3 text-[14px] text-ink-2">Or look up another company</p>
            <TickerSearch />
          </motion.div>
        </motion.div>
      </div>
    );

  const newestFirst = [...company.calls].reverse();
  return (
    <>
      <motion.header variants={stagger(0.08)} initial="hidden" animate="show" className="mx-auto max-w-[1080px] px-6 pt-16 sm:pt-20">
        <motion.p variants={reveal} className="text-eyebrow">
          <Link to="/" className="hover:underline">
            Companies
          </Link>
          <span className="mx-2 text-hairline">/</span>
          {company.ticker}
        </motion.p>
        <motion.h1 variants={reveal} className="text-hero mt-3">
          {company.company}
        </motion.h1>
        <motion.p variants={reveal} className="mt-5 max-w-[760px] text-pretty text-[24px] font-medium leading-[1.35] tracking-[-0.02em] text-ink">
          {companyHeadline(company)}
        </motion.p>
        <motion.p variants={reveal} className="mt-3 max-w-[760px] text-[18px] leading-[1.45] text-ink-2">
          {companyDetail(company)}
        </motion.p>
        <motion.div variants={reveal} className="mt-8 flex flex-wrap gap-3">
          <PillLink to={`/calls/${latest.call_id}`}>Open the latest call</PillLink>
          <PillLink to={`/analyze?ticker=${encodeURIComponent(company.ticker)}&company=${encodeURIComponent(company.company)}`} variant="secondary">
            Add another call
          </PillLink>
        </motion.div>
      </motion.header>

      <Block title="How direct were they, call by call?" intro="Each bar is one earnings call, oldest on the left. The number on top is the share of questions that got a full answer. Tap a bar to open that call.">
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={gentle}
          className="rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-8"
        >
          <TrendBars calls={company.calls} currentId={latest.call_id} />
          <div className="mt-6 border-t border-hairline/60 pt-4">
            <VerdictLegend note="The outlined bar is the latest call." />
          </div>
        </motion.div>
      </Block>

      {(topicsPending || topics.length > 0) && (
        <Block title="What analysts keep asking about" intro={topicsIntro(topics)}>
          {topicsPending ? (
            <Skeleton className="h-[320px] rounded-[var(--radius-card)]" />
          ) : (
            <div className="rounded-[var(--radius-card)] bg-surface p-6 ring-1 ring-hairline/60 sm:p-8">
              <TopicBars topics={topics} />
              <div className="mt-6 border-t border-hairline/60 pt-4">
                <VerdictLegend note={`Across ${plural(latestReview?.pressure_calls.length ?? 0, "call")}. A question can touch more than one topic.`} />
              </div>
            </div>
          )}
        </Block>
      )}

      <Block title="Every call" intro={`Newest first. ${plural(company.calls.length, "call")}, ${company.questions} questions, ${Math.round((answerRate(company) ?? 0) * 100)}% fully answered overall.`}>
        <motion.ul variants={stagger(0.05)} initial="hidden" whileInView="show" viewport={{ once: true, margin: "-40px" }} className="grid gap-3">
          {newestFirst.map((call) => (
            <CallRow key={call.call_id} call={call} />
          ))}
        </motion.ul>
      </Block>
    </>
  );
}
