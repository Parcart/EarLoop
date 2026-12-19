import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

import { Button } from "@/components/ui/button";

type SessionErrorBoundaryProps = {
  children: ReactNode;
  onReset: () => void;
};

type SessionErrorBoundaryState = {
  error: Error | null;
};

export class SessionErrorBoundary extends Component<SessionErrorBoundaryProps, SessionErrorBoundaryState> {
  state: SessionErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): SessionErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("[SessionErrorBoundary] session flow crashed", error, info.componentStack);
  }

  private handleReset = () => {
    this.setState({ error: null });
    this.props.onReset();
  };

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;

    return (
      <div className="grid min-h-full w-full place-items-center px-6 py-10">
        <div className="w-full max-w-lg rounded-3xl border border-red-300/15 bg-[#090b13]/90 p-8 text-center shadow-2xl">
          <h1 className="text-xl font-semibold text-white">Не удалось открыть персонализацию</h1>
          <p className="mt-3 text-sm leading-6 text-white/60">{error.message}</p>
          <Button type="button" className="mt-6" onClick={this.handleReset}>
            Вернуться на главную
          </Button>
        </div>
      </div>
    );
  }
}

export function SessionFlowError({ error }: { error: Error }): never {
  throw error;
}
