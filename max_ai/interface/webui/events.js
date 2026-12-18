// max_ai's own events, which the original page has no place for: calls that wait for the user (an approval, the
// questions of ask_user, a plan to accept), the list of todos, and a note of the harness. app.js hands them here.
(() => {
  "use strict";

  // one card per call that waits; it answers once, then says what was chosen
  const card = (title) => {
    const box = el("div", "ask-card");
    box.append(el("div", "ask-title", title));
    return box;
  };
  const button = (label, kind, run) => {
    const node = el("button", `ask-button ${kind}`, label);
    node.type = "button";
    node.addEventListener("click", run);
    return node;
  };
  const settle = (box, said) => {
    box.querySelectorAll("button, input, textarea").forEach((n) => { n.disabled = true; });
    box.classList.add("settled");
    box.append(el("div", "ask-said", said));
  };
  const reply = async (box, path, body, said) => {
    try {
      await api(at(path), body);
      settle(box, said);
    } catch (err) {
      notice(err.message);
    }
  };
  const preview = (parameters) => {
    const text = typeof parameters.command === "string" ? parameters.command : JSON.stringify(parameters, null, 2);
    return el("pre", "ask-args", text.length > 2000 ? text.slice(0, 2000) + "…" : text);
  };

  // 1. A call waits for approval: approve or deny it, this once
  function approval(call) {
    const box = card(`Approve ${call.tool_name}?`);
    box.append(preview(call.parameters || {}));
    const row = el("div", "ask-row");
    row.append(
      button("Approve", "primary", () => reply(box, "approve", { call_id: call.call_id, approve: true }, "Approved")),
      button("Deny", "", () => reply(box, "approve", { call_id: call.call_id, approve: false }, "Denied")));
    box.append(row);
    return box;
  }

  // 2. The model asks: one block per question, a choice or a written answer each
  function questions(call) {
    const asked = (call.parameters && call.parameters.questions) || [];
    const box = card("The model asks");
    const fields = asked.map((q, i) => {
      const block = el("fieldset", "ask-question");
      block.append(el("legend", "", q.question));
      const kind = q.multi_select ? "checkbox" : "radio";
      for (const option of q.options || []) {
        const label = el("label", "ask-option");
        const input = el("input");
        input.type = kind;
        input.name = `${call.call_id}-${i}`;
        input.value = option.label;
        label.append(input, el("b", "", option.label));
        if (option.description) label.append(el("span", "", option.description));
        block.append(label);
      }
      const own = el("input", "ask-own");
      own.placeholder = q.options && q.options.length ? "Or write your own answer" : "Your answer";
      block.append(own);
      box.append(block);
      return { q, block, own };
    });
    const send = () => {
      const answers = {};
      for (const { q, block, own } of fields) {
        const picked = [...block.querySelectorAll("input:checked")].map((n) => n.value);
        const answer = own.value.trim() ? (q.multi_select ? [...picked, own.value.trim()] : own.value.trim())
          : q.multi_select ? picked : picked[0];
        if (answer && answer.length) answers[q.question] = answer;
      }
      reply(box, "answer", { call_id: call.call_id, answers }, "Answered");
    };
    const row = el("div", "ask-row");
    row.append(button("Send answers", "primary", send));
    box.append(row);
    return box;
  }

  // 3. A plan waits: accept it, or say what to change
  function plan(call) {
    const box = card("Accept this plan?");
    box.append(todoList((call.parameters && call.parameters.todos) || []));
    const comment = el("textarea", "ask-own");
    comment.rows = 2;
    comment.placeholder = "What would you change? (optional)";
    const row = el("div", "ask-row");
    row.append(
      button("Accept", "primary", () => reply(box, "answer", { call_id: call.call_id, accept: true }, "Accepted")),
      button("No", "", () => reply(box, "answer", { call_id: call.call_id, accept: false,
                                                   comment: comment.value }, "Not accepted")));
    box.append(comment, row);
    return box;
  }

  // the list of todos, marked [ ] to do, [>] doing, [x] done
  const MARKS = { pending: "[ ]", in_progress: "[>]", done: "[x]" };
  function todoList(todos) {
    const list = el("ul", "todo-list");
    for (const todo of todos) {
      const item = el("li", `todo ${todo.status}`);
      item.append(el("span", "todo-mark", MARKS[todo.status] || "[ ]"), el("span", "", todo.content));
      list.append(item);
    }
    return list;
  }

  window.maxaiEvents = {
    waiting(ev) {
      closeBlocks();
      endGroup();
      for (const call of ev.calls || []) {
        const ask = call.needs === "approval" ? approval(call)
          : call.tool_name === "write_todos" ? plan(call) : questions(call);
        add(ask);
      }
      toBottom();
    },
    // the list is redrawn in place: one list per conversation, as it is now
    todos(ev) {
      const box = el("div", "todo-card");
      box.append(el("div", "ask-title", "To do"), todoList(ev.todos || []));
      if (view.todos && view.todos.isConnected) view.todos.replaceWith(box);
      else { closeBlocks(); endGroup(); add(box); }
      view.todos = box;
      toBottom();
    },
    note(ev) {
      closeBlocks();
      endGroup();
      add(el("div", ev.error ? "note err" : "note", ev.text));
    },
  };
})();
