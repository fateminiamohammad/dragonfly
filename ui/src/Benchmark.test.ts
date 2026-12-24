import { expect, it } from 'vitest';
import { results } from './Benchmark';

it('keeps answer indices aligned when comparing a subset', () => {
  const data = {
    suite: 'test',
    cases: [{category:'Math',question:'a',answer:'A'}, {category:'Python',question:'b',answer:'C'}],
    runs: [['A','B'],['B','C'],['A','C']].map((answers,i)=>({model:String(i),seconds:1,answers})),
  };
  expect(results(data,'All').counts).toEqual([1,1,2]);
  const {counts,rows} = results(data,'Python');
  expect(counts).toEqual([0,1,1]);
  expect(rows[0].correct).toEqual([false,true,true]);
});
