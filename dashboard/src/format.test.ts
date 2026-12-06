import { describe, expect, it } from "vitest";
import { bps, fixed, grouped, pct, ticks } from "./format";

describe("format", () => {
  it("renders non-finite values explicitly", () => {
    expect(fixed(null, 2)).toBe("n/a");
    expect(fixed(Number.NaN, 2)).toBe("n/a");
    expect(pct(undefined)).toBe("n/a");
    expect(bps(Number.POSITIVE_INFINITY)).toBe("n/a");
  });
  it("formats percentages and basis points", () => {
    expect(pct(0.05125, 3)).toBe("5.125%");
    expect(bps(12.345)).toBe("12.3 bp");
  });
  it("groups thousands independent of locale", () => {
    expect(grouped(1234567.891, 2)).toBe("1,234,567.89");
    expect(grouped(-1000)).toBe("-1,000");
    expect(grouped(999)).toBe("999");
  });
  it("produces ordered ticks inside the range", () => {
    const t = ticks(0, 10, 5);
    expect(t[0]).toBe(0);
    expect(t.at(-1)).toBe(10);
    expect(t.every((v, i) => i === 0 || v > (t[i - 1] ?? -Infinity))).toBe(true);
    expect(ticks(1, 1)).toEqual([1]);
  });
});
