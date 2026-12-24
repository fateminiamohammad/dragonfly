import { describe, expect, it } from 'vitest';
import { modelLabel } from './Agent';

describe('coding model options', () => {
  const option = { id: 'small', model: 'fixture', label: 'Small', available: true };
  it('keeps the available model label short', () => {
    expect(modelLabel(option)).toBe('Small');
  });
  it('distinguishes system RAM and GPU memory limits', () => {
    expect(modelLabel({ ...option, available: false, reason: 'ram_budget' })).toContain('RAM');
    expect(modelLabel({ ...option, available: false, reason: 'gpu_budget' })).toContain('GPU memory');
  });
});
