import type { FormEvent, ReactNode } from "react";

import type { Mode } from "../api";

const MODES: Array<{ value: Mode; label: string; description: string }> = [
  {
    value: "rerank",
    label: "Smart (recommended)",
    description: "Looks by name, by words and by meaning, then rereads the best results to rank them.",
  },
  {
    value: "hybrid",
    label: "Fast",
    description: "Looks by name, by words and by meaning, without rereading the results.",
  },
  {
    value: "semantic",
    label: "By meaning",
    description: "Finds what you describe, even when it is written in other words.",
  },
  {
    value: "keyword",
    label: "By keywords",
    description: "Finds the exact words you typed.",
  },
  {
    value: "symbol",
    label: "By exact name",
    description: "Finds a function or a class by its name, such as Client.send.",
  },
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
  /** The main thing on the page: a bigger search bar. */
  large?: boolean;
  children?: ReactNode;
}

/** The question field shared by every panel, with its submit button and examples. */
export function QueryForm(props: Props) {
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (props.value.trim() && !props.busy && !props.disabled) props.onSubmit();
  };
  return (
    <form className={props.large ? "query large" : "query"} onSubmit={submit}>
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
      {props.mode && (
        <p className="muted hint mode-hint">
          {MODES.find((mode) => mode.value === props.mode)?.description}
        </p>
      )}
      {props.examples && props.examples.length > 0 && (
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
