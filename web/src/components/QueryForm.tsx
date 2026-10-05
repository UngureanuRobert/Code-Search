import type { FormEvent, ReactNode } from "react";

import type { Mode } from "../api";

const MODES: Array<{ value: Mode; label: string }> = [
  { value: "rerank", label: "Combined + reranker (best, slow on a CPU)" },
  { value: "hybrid", label: "Combined" },
  { value: "semantic", label: "By meaning" },
  { value: "keyword", label: "By keywords" },
  { value: "symbol", label: "By name" },
];

interface Props {
  label: string;
  placeholder: string;
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  submitText: string;
  busy: boolean;
  disabled?: boolean;
  /** Present when the search mode can be chosen. */
  mode?: Mode;
  onModeChange?: (mode: Mode) => void;
  /** Queries to try: clicking one fills the field. */
  examples?: string[];
  children?: ReactNode;
}

/** The question field shared by every panel, with its submit button and examples. */
export function QueryForm(props: Props) {
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (props.value.trim() && !props.busy && !props.disabled) props.onSubmit();
  };
  return (
    <form className="query" onSubmit={submit}>
      <label>
        <span>{props.label}</span>
        <input
          type="text"
          value={props.value}
          placeholder={props.placeholder}
          maxLength={500}
          disabled={props.disabled}
          onChange={(event) => props.onChange(event.target.value)}
        />
      </label>
      <div className="query-row">
        {props.mode && props.onModeChange && (
          <label className="inline">
            <span>Mode</span>
            <select
              value={props.mode}
              onChange={(event) => props.onModeChange?.(event.target.value as Mode)}
            >
              {MODES.map((mode) => (
                <option key={mode.value} value={mode.value}>
                  {mode.label}
                </option>
              ))}
            </select>
          </label>
        )}
        {props.children}
        <button type="submit" disabled={props.busy || props.disabled || !props.value.trim()}>
          {props.busy ? "Working…" : props.submitText}
        </button>
      </div>
      {props.examples && (
        <p className="examples">
          Try:{" "}
          {props.examples.map((example) => (
            <button
              type="button"
              className="chip"
              key={example}
              disabled={props.disabled}
              onClick={() => props.onChange(example)}
            >
              {example}
            </button>
          ))}
        </p>
      )}
    </form>
  );
}
